"""Replay complete layouts with changing neighbours, one ordering at a time."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import time
import numpy as np
import cv2
import shapely as sh
from seams.board import audit, load, scores
from seams.guard import Limits
from seams.model import Ranker
from seams.repair import repair


def width_mask(faces, limits=Limits()):
    """Vectorized equivalent of guard.sound, one mark per piece."""
    post = sh.buffer(faces, -.5*limits.kerf_mm, quad_segs=12)
    core = sh.buffer(post, -limits.core_mm, quad_segs=12)
    reach = sh.buffer(core, limits.core_mm+limits.reach_mm, quad_segs=12)
    return ((sh.get_type_id(post) == 3) & ~sh.is_empty(post) &
            (sh.get_type_id(core) == 3) & ~sh.is_empty(core) & sh.covers(reach, post))


def measure(board, faces, initial, width):
    old, _, original = initial
    audited = audit(faces, board.domain)
    clear, per, iou = scores(board, faces)
    safe = width_mask(faces)
    return dict(pieces=len(faces), probes=len(clear), open=int((clear >= .65).sum()),
                intact=int((per >= .65).sum()), mean_iou=float(iou.mean()),
                min_delta=float((iou-original).min()), width=int(safe.sum()),
                regressed=int((width & ~safe).sum()),
                gained=int(((old < .65) & (clear >= .65)).sum()),
                lost=int(((old >= .65) & (clear < .65)).sum()),
                area_error=audited["area_error_mm2"], difference=audited["difference_mm2"])


def run(job):
    path, folder, context = job
    seed = int(path.stem)
    cv2.setNumThreads(1)
    net = Ranker()
    board = load(path)
    initial = scores(board)
    width = width_mask(board.faces)
    rows = []
    methods = [("start", 0)] + [(method, k) for k in (1, 3)
                                for method in ("first", "proxy", "model")]
    if context is not None:
        methods.extend([("teacher", 0), ("second", 0)])
    # Rotate timed calls to distribute warm-up over the three orderings.
    body = methods[1:7]
    n = seed % len(body)
    methods[1:7] = body[n:]+body[:n]
    for name, budget in methods:
        record = folder / f"{seed}-{name}-{budget}.json"
        if record.exists():
            rows.append(json.loads(record.read_text(encoding="utf-8")))
            continue
        stats = {}
        elapsed = 0.
        if name == "start":
            faces = board.faces
        elif not budget:
            with np.load(context / f"{seed}-{name}.npz", allow_pickle=False) as z:
                faces = sh.from_wkb([v.tobytes() for v in np.split(z["wkb"], z["ends"])])
        else:
            now = time.perf_counter()
            faces, stats = repair(board, net if name == "model" else name, budget)
            elapsed = time.perf_counter()-now
        measured = measure(board, faces, initial, width)
        if budget and (measured["lost"] or measured["regressed"] or measured["min_delta"] < -.06000001):
            raise RuntimeError(f"Regression on board {seed} using {name} with {budget} checks")
        row = dict(seed=seed, method=name, budget=budget, seconds=round(elapsed, 6), **measured)
        row.update({s:stats.get(s, 0) for s in ("queries", "moves", "checks", "pass",
                    "topology", "miss", "collateral", "fidelity", "width_fail")})
        row["width_fail"] = stats.get("width", 0)
        record.write_text(json.dumps(row), encoding="utf-8")
        rows.append(row)
    print(seed, " ".join(f"{r['method']}{r['budget']}={r['open']}" for r in rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", type=Path, default=Path("work/boards/test"))
    parser.add_argument("--out", type=Path, default=Path("work/replay"))
    parser.add_argument("--context", type=Path, help="Include the two earlier IVER baselines")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    boards = sorted(args.boards.glob("*.npz"))[:args.limit]
    if not boards:
        parser.error("Unpack the benchmark first with scripts/derive.py")
    jobs = [(p, args.out, args.context) for p in boards]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [r for result in pool.map(run, jobs) for r in result]
    rows.sort(key=lambda r:(r["seed"], r["budget"], r["method"]))
    with (args.out/"replay.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
