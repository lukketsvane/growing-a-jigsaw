"""Evaluate the frozen study or rehearse its exact protocol on development data.

The recipe covers every scoring pass. A missing file, a changed checkpoint or
a duplicate record is an experiment error. A failed geometry is an outcome.
"""

import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.bench import run
from scripts.estimates import index, lines, metrics
from scripts.place_bench import design, generate, setting
from scripts.study_cases import ROOT, SETS, job
from scripts.synthetic import library, read_layout, save_layout

STUDY = ROOT / "results" / "study"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(root, name, checks):
    """Only plain checkpoint files are allowed in a recipe."""
    if Path(name).name != name or not name.endswith(".npz") or name not in checks:
        raise ValueError(f"Unregistered model {name}")
    file = root / name
    if sha(file.read_bytes()) != checks[name]:
        raise ValueError(f"Checkpoint has changed {name}")
    return str(file)


def settings(recipe, folder, keys):
    """Validate all required models before the first measurement."""
    controls = {}
    checks = recipe["weights"]
    labels = set()
    for trial in recipe["blocks"]:
        labels.update(trial["methods"])
    if not keys <= labels:
        raise ValueError(f"Unknown trials {keys - labels}")
    for label in sorted(keys):
        spec = recipe["methods"][label]
        pose = spec["placement"]
        cfg = recipe["placements"][pose]
        if pose not in controls:
            required = []

            def require(filename):
                required.append(filename)
                verify(folder, filename, checks)

            controls[pose] = setting(cfg["rule"], folder, folder, require=require)
            if sorted(required) != sorted(cfg["weights"]):
                raise ValueError(f"Declared placement files do not match {pose}")
    rules = {}
    for label in sorted(keys):
        rule = recipe["methods"][label]["allocator"]
        if rule.endswith(".npz"):
            from scripts.bench import checkpoint

            rule = verify(folder, rule, checks)
            checkpoint(rule)
        elif rule != "distance" and not rule.startswith(
            ("protect/", "path/", "bridge/", "claim/", "phase/", "direct/")
        ):
            raise ValueError(f"Unknown control {rule}")
        rules[label] = rule
    return controls, rules


def cases(recipe, inputs, groups, choices, partition, limit):
    """Group all requested outcomes of the same kind at one placement."""
    i, m = partition
    if not 0 <= i < m:
        raise ValueError("Use sharding indices 0 <= i < m")
    manifest = {}
    for row in inputs:
        key = row["group"], row["seed"]
        if key in manifest:
            raise ValueError("Duplicate sheet")
        manifest[key] = row
    if set(groups) - {k for k, _ in manifest}:
        raise ValueError("Unknown group")
    planned = {}
    done = set()
    for block in recipe["blocks"]:
        styles = tuple(block.get("styles", ["grown"]))
        slides = block.get("motion", False)
        for group in block["sets"]:
            if group not in groups:
                continue
            ordered = sorted(s for g, s in manifest if g == group)[:limit]
            for seed in ordered[i::m]:
                for label in block["methods"]:
                    if label not in choices:
                        continue
                    pose = recipe["methods"][label]["placement"]
                    for style in styles:
                        item = (group, seed, label, style)
                        if item in done:
                            raise ValueError(f"Duplicate scheduled outcome {item}")
                        done.add(item)
                    planned.setdefault((group, seed, pose), {}).setdefault(
                        (styles, slides), []
                    ).append(label)
    for (group, seed, pose), actions in planned.items():
        yield manifest[group, seed], pose, actions


@lru_cache(maxsize=1)
def devbank():
    return library("valid")


def practice_rows(count):
    """Substitute nine-piece development inputs, retaining the recipe's decisions."""
    rows = []
    for seed in range(820000, 820000 + count):
        shapes, _, n, _, _ = design(devbank(), seed, 3)
        rows.append(
            dict(
                group="fixed9",
                seed=seed,
                n=n,
                gaps=sum(len(shapes[i % len(shapes)].slots) for i in range(n)),
            )
        )
    return rows


def layout_key(layout):
    """Hash the unrounded control polygons and opening axes, independently of ZIP metadata."""
    h = hashlib.sha256()
    h.update(layout.domain.wkb)
    for t in layout.targets:
        h.update(t.wkb)
    for q in layout.openings:
        h.update(
            np.asarray(
                [q.owner, q.radius, q.height, *np.ravel(q.path)], dtype="<f8"
            ).tobytes()
        )
    return h.hexdigest()


def pose_for(root, row, name, params, practice, steps):
    """Cache placed inputs, never a successful output in lieu of a failure."""
    group, seed = row["group"], row["seed"]
    path = root / name / group / f"{seed}.npz"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if data.get("error"):
            return path, data
        if data["layout"] != layout_key(read_layout(path)):
            raise ValueError(f"Changed cached geometry {path.name}")
        return path, data
    spec = design(devbank(), seed, 3) if practice else job(group, seed)
    t = time.perf_counter()
    try:
        board = generate(*spec, steps, params)
    except (
        ValueError,
        FloatingPointError,
        RuntimeError,
        sh.errors.GEOSException,
    ) as exc:
        data = dict(
            placement_s=time.perf_counter() - t, error=f"placement failed ({exc})"
        )
    else:
        dt = time.perf_counter() - t
        if len(board.openings) != row["gaps"] or len(board.targets) != row["n"]:
            raise AssertionError("Placement changed a source denominator")
        save_layout(path, board)
        placed = read_layout(path)
        key = layout_key(placed)
        if key != layout_key(board):
            raise ValueError("Placement changed on disk")
        data = dict(
            layout=key,
            placement_s=dt,
            upright=bool(spec[4]),
            scale_mean=float(board.poses[:, 3].mean()),
            scale_min=float(board.poses[:, 3].min()),
        )
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    return path, data


def evaluate(
    requests, controls, rules, root, stream, done, identity, practice, device, steps
):
    for i, (row, pose, actions) in enumerate(requests):
        group, seed = row["group"], row["seed"]
        if not any(
            (group, seed, t, s) not in done
            for (styles, _), labels in actions.items()
            for t in labels
            for s in styles
        ):
            continue
        path, details = pose_for(root, row, pose, controls[pose], practice, steps)
        for (styles, slide), labels in actions.items():
            batch = [
                (t, rules[t])
                for t in labels
                if any((group, seed, t, s) not in done for s in styles)
            ]
            if not batch:
                continue
            if details.get("error"):
                data = [
                    dict(
                        split=group,
                        seed=seed,
                        n=row["n"],
                        gaps=row["gaps"],
                        style=s,
                        trial=t,
                    )
                    for t, _ in batch
                    for s in styles
                ]
            else:
                data = run((path, batch, device, styles, slide))
            if len(data) != len(batch) * len(styles):
                raise ValueError("Wrong number of outcomes")
            for r in data:
                key = r["split"], r["seed"], r["trial"], r["style"]
                if key in done:
                    continue
                if (r["split"], r["seed"], r["n"], r["gaps"]) != (
                    group,
                    seed,
                    row["n"],
                    row["gaps"],
                ):
                    raise AssertionError("Replayed a different task")
                metrics(r, row)
                done.add(key)
                r.update(details, placement=pose, study=identity)
                stream.write(
                    json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
                )
        stream.flush()
        if (i + 1) % 4 == 0 or i + 1 == len(requests):
            print(i + 1, "/", len(requests), len(done), "observations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=STUDY / "models.json")
    parser.add_argument("--inputs", type=Path, default=STUDY / "inputs.jsonl")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "study")
    parser.add_argument("--cache", type=Path, default=Path("work/study/layouts"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--sets", nargs="+", choices=SETS)
    parser.add_argument("--shard", nargs=2, type=int, default=[0, 1])
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--practice", type=int, default=0, help="Use 1–48 development sheets"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not 0 <= args.practice <= 48:
        parser.error("Use up to 48 practice sheets")
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    digest = sha(args.recipe.read_bytes())
    if args.practice:
        inputs = practice_rows(args.practice)
        groups = ["fixed9"]
        identity = "dev-" + digest
    else:
        if sha(args.inputs.read_bytes()) != recipe["inputs"]:
            raise ValueError("Unexpected input manifest")
        inputs = list(lines(args.inputs))
        groups = args.sets or list(SETS)
        identity = digest
    if args.methods and set(args.methods) - set(recipe["methods"]):
        parser.error("Unknown method")
    requests = list(
        cases(
            recipe,
            inputs,
            groups,
            args.methods or list(recipe["methods"]),
            args.shard,
            args.limit,
        )
    )
    if not requests:
        parser.error("No scheduled cases")
    keys = {
        t for _, _, actions in requests for labels in actions.values() for t in labels
    }
    controls, rules = settings(recipe, args.weights, keys)
    prev = []
    if args.out.exists():
        if not args.resume:
            parser.error("Choose a fresh file or supply --resume")
        prev = list(lines(args.out))
        if any(r["study"] != identity for r in prev):
            parser.error("Incompatible runs")
    manifest = {(r["group"], r["seed"]): r for r in inputs}
    for r in prev:
        metrics(r, manifest[r["split"], r["seed"]])
    done = set(index(prev))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.out.open("a", encoding="utf-8", newline="\n") as f,
        threadpool_limits(limits=1),
    ):
        evaluate(
            requests,
            controls,
            rules,
            args.cache / identity[:16],
            f,
            done,
            identity,
            args.practice,
            args.device,
            recipe["steps"],
        )
    print("complete", len(done), flush=True)


if __name__ == "__main__":
    main()
