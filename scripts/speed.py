"""Secondary CPU comparison for the two solvers on the same initial poses.

The timed code produces fitted polygons. Training, placement, loading,
verification, writing the SVG and computing metrics stay outside the timer.
Use a fresh interpreter. The repeated draws measure runtime, not accuracy.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.bench import render
from scripts.estimates import lines
from scripts.inspection import inspect
from scripts.study import ROOT, STUDY, layout_key, pose_for, settings, sha
from scripts.synthetic import read_layout
from seams.drawing import export_svg

METHODS = ("path-1441", "direct")


def summarize(results):
    """First take the median across repeats for each sheet and method."""
    seeds = sorted({r["seed"] for r in results})
    sample = {}
    seen = set()
    digests = {}
    for r in results:
        key = (r["seed"], r["method"])
        rep = key + (int(r["rep"]),)
        if rep in seen or r["method"] not in METHODS:
            raise ValueError(f"Unexpected result {rep}")
        seen.add(rep)
        if digests.setdefault(key, r["svg"]) != r["svg"]:
            raise ValueError(f"Different cuts on repeat {key}")
        sample.setdefault(key, []).append([float(r[j]) for j in ("cpu_s", "wall_s")])
    if not seeds:
        raise ValueError("Empty timing panel")
    counts = {len(sample.get((s, m), [])) for s in seeds for m in METHODS}
    if len(counts) != 1 or 0 in counts:
        raise ValueError("Unbalanced timing panel")
    n = counts.pop()
    if seen != {(s, m, k) for s in seeds for m in METHODS for k in range(n)}:
        raise ValueError("Missing or out-of-range repeat")
    v = np.array([[sample[s, m] for m in METHODS] for s in seeds])
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("Invalid measured time")
    times = np.median(v, axis=2)
    return dict(
        sheets=len(seeds),
        repeats=v.shape[2],
        median_s={
            k: np.median(times[:, i], axis=0).tolist() for i, k in enumerate(METHODS)
        },
        median_ratio=np.median(times[:, 1] / times[:, 0], axis=0).tolist(),
    )


def compare(out, cache, count=24, repeats=3):
    import torch

    if not 1 <= count <= 120 or repeats < 1:
        raise ValueError("Use 1 to 120 sheets and at least one repeat")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = STUDY / "models.json"
    cfg = json.loads(spec.read_text(encoding="utf-8"))
    digest = sha(spec.read_bytes())
    controls, rules = settings(cfg, ROOT / "weights" / "study", set(METHODS))
    if set(controls) != {"base"}:
        raise ValueError("Expected matched initial layouts")
    source = STUDY / "inputs.jsonl"
    if sha(source.read_bytes()) != cfg["inputs"]:
        raise ValueError("Input list changed")
    cases = sorted(
        (r for r in lines(source) if r["group"] == "fixed9"),
        key=lambda r: r["seed"],
    )[:count]
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with threadpool_limits(1), out.open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for i, row in enumerate(cases):
            seed = row["seed"]
            file, receipt = pose_for(
                cache / digest[:16], row, "base", controls["base"], False, cfg["steps"]
            )
            layout = read_layout(file)
            if layout_key(layout) != receipt["layout"]:
                raise ValueError("Unexpected layout")
            if i == 0:
                for method in METHODS:
                    render(layout, rules[method], seed, device="cpu")
            for rep in range(repeats):
                order = METHODS if (rep + i) % 2 == 0 else METHODS[::-1]
                for pos, method in enumerate(order):
                    start = time.perf_counter_ns()
                    cpu = time.process_time_ns()
                    result = render(layout, rules[method], seed, device="cpu")
                    cost = time.process_time_ns() - cpu
                    elapsed = time.perf_counter_ns() - start
                    stats = inspect(result, slides=False)
                    record = dict(
                        seed=seed,
                        rep=rep,
                        order=pos,
                        method=method,
                        cpu_s=cost / 1e9,
                        wall_s=elapsed / 1e9,
                        layout=receipt["layout"],
                        gaps=stats["gaps"],
                        robust=stats["robust"],
                        svg=sha(export_svg(result, result.faces).encode()),
                    )
                    if writer is None:
                        writer = csv.DictWriter(
                            stream, fieldnames=record, lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(record)
                    results.append(record)
            stream.flush()
            print(i + 1, "/", count, flush=True)
    return summarize(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("work/study/layouts"))
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    print("Process CPU and elapsed seconds, in that order")
    print(compare(**vars(args)))
