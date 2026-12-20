"""Reproduce the sheet-level estimates and paired uncertainty intervals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = (
    "rate",
    "occupancy",
    "intact",
    "retained",
    "width",
    "all_width",
    "iou",
    "recall",
    "coverage",
    "exported",
)
WINDOW = ("rate", "occupancy", "intact")


def lines(path):
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, start=1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path} line {i}") from exc


def index(records):
    """Reject duplicate observations, including duplicated resumptions."""
    rows = {}
    for r in records:
        key = (r["split"], r["seed"], r["trial"], r["style"])
        if key in rows:
            raise ValueError(f"Duplicated measurement {key}")
        rows[key] = r
    return rows


def metrics(data, row):
    n, m = row["n"], row["gaps"]
    if data["gaps"] != m or data["n"] != n:
        raise ValueError("A method changed the task")
    if data.get("error"):
        return np.zeros(len(OUTCOMES))
    if (
        not 0 <= data["robust"] <= data["intact"] <= data["single"] <= m
        or not 0 <= data["preserved"] <= n
        or not 0 <= data["width"] <= n
        or data["pieces"] != n
    ):
        raise ValueError("Inconsistent counts")
    v = np.array(
        [
            data["robust"] / max(m, 1),
            data["single"] / max(m, 1),
            data["intact"] / max(m, 1),
            data["preserved"] / n,
            data["width"] / n,
            int(data["width"] == n),
            data["iou"],
            data["recall"],
            data["coverage"],
            1.0,
        ]
    )
    if not (np.isfinite(v).all() and (v >= 0.0).all() and (v <= 1.0 + 1.0e-7).all()):
        raise ValueError("Inconsistent fractions")
    return v


def panel(rows, cases, group, variants, style="grown"):
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Require one or more distinct fitted methods")
    sample = sorted((r for r in cases if r["group"] == group), key=lambda r: r["seed"])
    if not sample or len({r["seed"] for r in sample}) != len(sample):
        raise ValueError(f"Check sheet list for {group}")
    eligible = np.array([r["gaps"] > 0 for r in sample])
    if not eligible.any():
        raise ValueError("No sheet in this group has measurable openings")
    out = []
    for r in sample:
        runs = []
        for method in variants:
            key = (group, r["seed"], method, style)
            if key not in rows:
                raise ValueError(f"No measurement for {key}")
            runs.append(metrics(rows[key], r))
        out.append(runs)
    return np.array(out, np.float64), eligible


def interval(z, level=0.95, draws=20000, seed=314159):
    """Percentile intervals. Each row, e.g. a paired difference, is one draw unit."""
    z = np.asarray(z)
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all() or not 0.0 < level < 1.0:
        raise ValueError("Expected finite sheet scores and a confidence level")
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for k in range(0, draws, 512):
        use = rng.integers(len(z), size=(min(512, draws - k), len(z)))
        means[k : k + len(use)] = z[use].mean(1)
    lo, hi = np.quantile(means, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return {
        "mean": float(z.mean()),
        "low": float(lo),
        "high": float(hi),
        "level": level,
        "sheets": len(z),
    }


def describe(x, eligible, method, fits):
    """Average training repetitions first. Secondary outcomes include blank sheets."""
    if len(fits) != x.shape[1]:
        raise ValueError("Missing or repeated fit")
    average = x.mean(axis=1)
    out = {
        "method": method,
        "sheets": len(x),
        "eligible": int(eligible.sum()),
        "fits": len(fits),
        "failures": int((1 - x[:, :, -1]).sum()),
    }
    for i, key in enumerate(OUTCOMES):
        v = average[:, i]
        out[key] = float((v[eligible] if key in WINDOW else v).mean())
    bands = interval(average[eligible, 0])
    for name in ("low", "high"):
        out["rate_" + name] = bands[name]
    return out


def paired(a, b, eligible, level=0.975):
    """Even a catastrophic allocation stays paired with its counterpart."""
    if a.shape[0] != b.shape[0] or len(a) != len(eligible):
        raise ValueError("Paired experiments must use the same sheets")
    d = (a.mean(1) - b.mean(1))[eligible, 0]
    return dict(
        interval(d, level),
        wins=int((d > 1.0e-12).sum()),
        ties=int((abs(d) <= 1.0e-12).sum()),
        losses=int((d < -1.0e-12).sum()),
    )


def compute(rows, cases, plan):
    summaries, contrasts = [], []
    for section in plan:
        name = section["name"]
        group, style = section["group"], section.get("style", "grown")
        matrices = {}
        for label, variants in section["methods"].items():
            x, eligible = panel(rows, cases, group, variants, style)
            matrices[label] = x
            info = dict(section=name, group=group, style=style)
            summaries.append(info | describe(x, eligible, label, variants))
            if len(variants) > 1:
                for i, k in enumerate(variants):
                    summaries.append(info | describe(x[:, i : i + 1], eligible, k, [k]))
        for target, control, confidence in section.get("differences", []):
            c = paired(matrices[target], matrices[control], eligible, confidence)
            contrasts.append(
                dict(section=name, group=group, style=style, method=target, control=control) | c
            )
    return summaries, contrasts


def write_csv(path, rows):
    if not rows:
        raise ValueError("No results")
    with path.open("w", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/study/inputs.jsonl")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("work/study"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = index(r for path in args.results for r in lines(path))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    summaries, contrasts = compute(data, list(lines(args.manifest)), plan)
    write_csv(args.out / "estimates.csv", summaries)
    write_csv(args.out / "differences.csv", contrasts)
    for r in contrasts:
        print(
            r["section"],
            r["method"],
            r["control"],
            "%.2f [%.2f, %.2f]" % tuple(100 * r[k] for k in ("mean", "low", "high")),
        )


if __name__ == "__main__":
    main()
