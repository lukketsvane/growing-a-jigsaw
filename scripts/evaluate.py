"""Reproduce the fixed-query comparison and its paired uncertainty."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from seams.queries import orders, read, board_metrics
from seams.model import Ranker

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("304.8", "250", "320x250", "280x330", "304.8", "210", "304.8", "380x280")


def size(seed):
    return SIZES[int(seed) % 8]


def summarize(values):
    return {key:float(np.mean([m[key] for m in values]))
            for key in ("value", "accept", "checked")}


def paired(seeds, diff, draws=20000):
    """Stratify on physical layout size and resample whole boards in pairs."""
    rng = np.random.default_rng(12603)
    groups = np.array([size(s) for s in seeds])
    resampled = np.zeros(draws)
    for group in np.unique(groups):
        block = diff[groups == group]
        resampled += rng.choice(block, (draws, len(block))).sum(1)
    lo, hi = np.quantile(resampled/len(seeds), [.025, .975])
    return dict(mean=float(diff.mean()), low=float(lo), high=float(hi),
                better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                same=int((diff == 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/static"))
    parser.add_argument("--model", type=Path, help="Override the released model")
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = args.data
    config = json.loads((ROOT/"MODEL_FREEZE.json").read_text())
    weights = args.model or ROOT/config["inference"]
    check = None if args.model else config["sha256"][config["inference"]]
    model = Ranker(weights, check)
    test = read(data/"test.npz")
    train, dev, boards = [set(read(data/f"{s}.npz").seed) for s in ("train", "pilot", "test")]
    assert not (train & dev or train & boards or dev & boards)
    assert boards == set(range(118400, 118464))
    assert np.array_equal(test.valid, test.y[:, :, 0] >= 0)
    no_moves = int((~test.valid.any(1)).sum())
    no_pass = int((~(test.y[:, :, 0] == 0).any(1)).sum())
    info = dict(boards=len(boards), queries=len(test.seed), moves=int(test.valid.sum()),
                empty=no_moves, no_admissible_move=no_pass,
                model_digest=hashlib.sha256(weights.read_bytes()).hexdigest(),
                test_digest=hashlib.sha256((data/"test.npz").read_bytes()).hexdigest())
    print(json.dumps(info, indent=2))
    names = {name:name for name in ("first", "random", "thin", "proxy")}
    for path in sorted((data/"replicas").glob("*.npz")):
        names[path.stem] = Ranker(path)
    names.update(model=model, oracle="oracle")
    detail = []
    summaries = {}
    primary = {}
    for name, method in names.items():
        scores = orders(test, method)
        summaries[name] = {}
        for budget in (1, 3):
            values = board_metrics(test, scores, budget)
            detail.extend(dict(name=name, budget=budget, size=size(v["seed"]), **v) for v in values)
            summaries[name][budget] = summarize(values)
            if budget == 1:
                primary[name] = values
                report = summaries[name][budget]
                print(f"{name:22s}   value {report['value']:.6f}    acceptance {report['accept']:.6f}")
    seeds = [m["seed"] for m in primary["model"]]
    effect = {}
    for key in ("value", "accept"):
        diff = np.array([a[key]-b[key] for a, b in zip(primary["model"], primary["proxy"])])
        effect[key] = paired(seeds, diff)
    print("Paired effect versus proxy", json.dumps(effect, indent=2))
    with (args.out/"per-board.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(detail)
    data = dict(info=info, results=summaries, effect=effect)
    (args.out/"comparison.json").write_bytes((json.dumps(data, indent=2)+"\n").encode())


if __name__ == "__main__":
    main()
