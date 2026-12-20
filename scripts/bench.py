"""Evaluate different growth rules on the exact same saved placements."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.baselines import baseline
from scripts.inspection import inspect
from scripts.synthetic import read_layout
from seams.competition import draw
from seams.predict import Field
from seams.tabs import add_tabs


@lru_cache(maxsize=24)
def checkpoint(path):
    return Field(path)


def render(layout, rule, seed, device="cpu"):
    if rule.startswith("direct/"):
        from scripts.optimize import direct

        return direct(layout, rule, seed, device)
    if rule.startswith("phase/"):
        from scripts.phase import grow

        return grow(layout, rule.split("/")[1], seed=seed, device=device)
    if rule == "model":
        return draw(layout, checkpoint(None))
    if rule.endswith(".npz"):
        return draw(layout, checkpoint(rule))
    return baseline(layout, rule)


def run(job):
    path, trials, device, styles, slides = job
    cv2.setNumThreads(1)
    layout = read_layout(path)
    seed = int(path.stem)
    n = len(layout.targets)
    rows = []
    order = np.random.default_rng(seed + 111).permutation(len(trials))
    for k in order:
        label, rule = trials[k]
        head = dict(
            seed=seed,
            split=path.parent.name,
            trial=label,
            n=n,
            gaps=len(layout.openings),
            coverage=layout.coverage,
        )
        with threadpool_limits(limits=1):
            try:
                # Read weights outside the timed section, as for repeated use.
                if rule.endswith(".npz") or rule == "model":
                    checkpoint(None if rule == "model" else rule)
                t = time.perf_counter()
                board = render(layout, rule, seed, device)
                elapsed = time.perf_counter() - t
            except (ValueError, FloatingPointError, RuntimeError, sh.errors.GEOSException) as exc:
                for style in styles:
                    rows.append(dict(head, style=style, error=str(exc)))
                continue
            for style in styles:
                try:
                    t = time.perf_counter()
                    faces = board.faces
                    notes = {}
                    if style == "corrected":
                        from seams.correction import improve

                        faces, notes = improve(board)
                    if style == "tabs":
                        faces, notes = add_tabs(board, seed=seed)
                    cost = time.perf_counter() - t
                    t = time.perf_counter()
                    report = inspect(board, faces, slides=slides)
                    rows.append(
                        dict(
                            head,
                            style=style,
                            seconds=elapsed,
                            joints_s=cost,
                            evaluation_s=time.perf_counter() - t,
                            **notes,
                        )
                        | report
                    )
                except (ValueError, FloatingPointError, sh.errors.GEOSException) as exc:
                    rows.append(dict(head, style=style, error=str(exc)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/packs"))
    parser.add_argument("--sets", nargs="+", default=["valid-3"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rules",
        nargs="+",
        default=["distance", "model"],
        help="rule or label=path/to/weights.npz",
    )
    parser.add_argument("--spec", type=Path, help="Override --rules with a JSON dictionary")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--styles", nargs="+", choices=("grown", "corrected", "tabs"), default=["grown"]
    )
    parser.add_argument("--skip-motion", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    pairs = [k.split("=", 1) if "=" in k else (k, k) for k in args.rules]
    if args.spec:
        pairs = list(json.loads(args.spec.read_text(encoding="utf-8")).items())
    if len(set(t for t, _ in pairs)) != len(pairs) or not pairs:
        parser.error("Supply unique, nonempty method names")
    if args.device.startswith("cuda") and args.jobs > 1:
        parser.error("Use a single worker on CUDA")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and not args.resume:
        parser.error("Choose a fresh output name or use --resume")
    done = set()

    def key(r):
        return r["split"], r["seed"], r["trial"], r["style"]

    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            record = key(json.loads(line))
            if record in done:
                parser.error(f"Duplicate observation {record}")
            done.add(record)
    jobs = []
    for group in args.sets:
        paths = sorted((args.root / group).glob("*.npz"))[: args.limit]
        if not paths:
            parser.error(f"No layouts in {args.root / group}")
        for path in paths:
            chosen = [
                (label, rule)
                for label, rule in pairs
                if any((group, int(path.stem), label, style) not in done for style in args.styles)
            ]
            if chosen:
                jobs.append((path, chosen, args.device, args.styles, not args.skip_motion))
    from contextlib import nullcontext

    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else nullcontext()
    with args.out.open("a", encoding="utf-8", newline="\n") as f, pool as executor:
        iterable = executor.map(run, jobs) if executor else map(run, jobs)
        for k, rows in enumerate(iterable):
            for r in rows:
                if key(r) in done:
                    continue
                f.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
                done.add(key(r))
            f.flush()
            if (k + 1) % 4 == 0 or k + 1 == len(jobs):
                print(k + 1, "/", len(jobs), len(done), "observations", flush=True)


if __name__ == "__main__":
    main()
