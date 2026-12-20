"""Verify the frozen tasks, release tables, window audit and timings offline."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.estimates import compute, index, lines, metrics, paired, panel, write_csv
from scripts.speed import METHODS, summarize
from scripts.study import ROOT, SETS, STUDY, cases, sha, verify

# Digests at the protocol freeze (382e67e). Check before loading any models.
PLAN = "f0b572d6cd1ecc42854f9d3100ea4ea9109dd95d493aca898d1f8838a8daac5d"
MODELS = "6e0ea44b936382daa5bb704a9559710e61e52ea5bf7924902040aff2dd1b4958"


def check_rows(recipe, digest, manifest, rows):
    """Check all scheduled cells, including controls and failed attempts."""
    poses = {}
    seen = set()
    for task, pose, batches in cases(
        recipe, manifest, list(SETS), list(recipe["methods"]), (0, 1), None
    ):
        for (styles, _), methods in batches.items():
            for method in methods:
                for style in styles:
                    key = (task["group"], task["seed"], method, style)
                    if key not in rows:
                        raise ValueError(f"Missing observation {key}")
                    data = rows[key]
                    if data.get("study") != digest or data.get("placement") != pose:
                        raise ValueError(f"Different protocol or placement {key}")
                    if data["upright"] != task["upright"]:
                        raise ValueError(f"Different orientation constraint {key}")
                    label = key[:2] + (pose,)
                    if poses.setdefault(label, data["layout"]) != data["layout"]:
                        raise ValueError(f"Different layouts for the same pose {label}")
                    metrics(data, task)
                    seen.add(key)
    extra = rows.keys() - seen
    if extra:
        raise ValueError(f"Unscheduled observation {min(extra)}")
    return len(poses)


def records(path):
    with path.open(newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def check_windows(rows, path):
    groups = defaultdict(dict)
    models = {"pixel": "point-1441", "path": "path-1441"}
    for r in records(path):
        if r["model"] not in models:
            raise ValueError(f"Unknown window model {r['model']}")
        k = (r["split"], int(r["seed"]), models[r["model"]], "grown")
        i = int(r["window"])
        if k not in rows or k[0] != "fixed9" or i in groups[k] or r["error"]:
            raise ValueError(f"Unexpected window {k} at {i}")
        values = tuple(int(r[t]) for t in ("raw", "routed", "success"))
        if any(t not in (0, 1) for t in values):
            raise ValueError(f"Nonbinary flag for window {i} on {k}")
        groups[k][i] = values
    totals = {m: [0, 0, 0] for m in models.values()}
    for key, r in rows.items():
        group, _, trial, style = key
        if group != "fixed9" or trial not in totals or style != "grown":
            continue
        v = groups[key]
        if (
            set(v) != set(range(r["gaps"]))
            or sum(t[2] for t in v.values()) != r["robust"]
        ):
            raise ValueError(f"Window audit disagrees with table {key}")
        for t in v.values():
            for col in range(3):
                totals[trial][col] += t[col]
    return totals


def check_timings(rows, path):
    trials = list(records(path))
    expected = {
        (seed, m, rep)
        for seed in range(720000, 720024)
        for m in ("path-1441", "direct")
        for rep in range(3)
    }
    for t in trials:
        key = int(t["seed"]), t["method"], int(t["rep"])
        if key not in expected:
            raise ValueError(f"Unexpected timing {key}")
        order = METHODS if (key[0] + key[2]) % 2 == 0 else METHODS[::-1]
        if order.index(key[1]) != int(t["order"]):
            raise ValueError(f"Wrong timing order {key}")
        expected.remove(key)
        r = rows["fixed9", key[0], key[1], "grown"]
        if (int(t["gaps"]), int(t["robust"]), t["layout"]) != (
            r["gaps"],
            r["robust"],
            r["layout"],
        ):
            raise ValueError(f"Timing and test used different inputs or counts {key}")
    if expected:
        raise ValueError("Incomplete timing panel")
    return summarize(trials)


def check_refit(source, manifest):
    """Estimate the same contrast with a second set of fits on the same sheets."""
    rows = index(lines(source))
    sample = [r for r in manifest if r["group"] == "fixed9"]
    if len(rows) != len(sample) * 6:
        raise ValueError("Incomplete six-model repeat")

    def group(name):
        return panel(
            rows, sample, "fixed9", [f"{name}-{s}" for s in (1441, 2557, 7993)]
        )

    path, keep = group("path")
    point, _ = group("point")
    return paired(path, point, keep) | {
        "point": float(point[keep, :, 0].mean()),
        "path": float(path[keep, :, 0].mean()),
    }


def check_tips(rows, source):
    """Check that the width supplement accounts for each rejected piece."""
    expected = {
        seed: r["n"] - r["width"]
        for (g, seed, m, s), r in rows.items()
        if (g, m, s) == ("mix100", "both", "grown") and r["n"] != r["width"]
    }
    seen = set()
    areas = []
    for r in records(source):
        key = seed, face = int(r["seed"]), int(r["face"])
        if key in seen or seed not in expected or not 1 <= face <= 100:
            raise ValueError(f"Unexpected tip {key}")
        seen.add(key)
        expected[seed] -= 1
        if not (
            int(r["inset_components"]) == int(r["core_components"]) == 1
            and 0 < float(r["uncovered_mm2"]) < float(r["inset_mm2"])
        ):
            raise ValueError(f"Changed width failure {key}")
        areas.append(float(r["uncovered_mm2"]))
    if any(expected.values()):
        raise ValueError("Missing or extra width failures")
    return len(seen), max(areas, default=0.0)


def check(folder):
    models = (folder / "models.json").read_bytes()
    analysis = (folder / "analysis.json").read_bytes()
    digest = sha(models)
    if digest != MODELS or sha(analysis) != PLAN:
        raise ValueError("Frozen protocol changed")
    recipe = json.loads(models)
    source = folder / "inputs.jsonl"
    if sha(source.read_bytes()) != recipe["inputs"]:
        raise ValueError("Changed input manifest")
    for model in recipe["weights"]:
        verify(ROOT / "weights" / "study", model, recipe["weights"])
    manifest = list(lines(source))
    results = index(lines(folder / "sheets.jsonl"))
    count = check_rows(recipe, digest, manifest, results)
    print(f"{len(manifest)} sheets, {count} layouts, {len(results)} records")
    print("Recorded failures", sum(bool(r.get("error")) for r in results.values()))
    plan = json.loads(analysis)
    a, b = compute(results, manifest, plan)
    with TemporaryDirectory() as d:
        for name, rows in (("estimates.csv", a), ("differences.csv", b)):
            file = Path(d) / name
            write_csv(file, rows)
            if file.read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"Table differs from its observations {name}")
    print("Windows", check_windows(results, folder / "windows.csv"))
    print("Timings", check_timings(results, folder / "timing.csv"))
    print("Tips and maximum missed area", check_tips(results, folder / "width.csv"))
    print("Secondary refit", check_refit(folder / "refit.jsonl", manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=STUDY)
    parser.add_argument("--refit", type=Path, help="Score 720 fresh bench rows instead")
    args = parser.parse_args()
    if args.refit:
        print(check_refit(args.refit, list(lines(args.folder / "inputs.jsonl"))))
        return
    check(args.folder)


if __name__ == "__main__":
    main()
