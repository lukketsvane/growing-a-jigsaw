"""Export the paper's 100-piece sheet before and after local edits."""

import argparse
import csv
import json
from pathlib import Path

from scripts.estimates import index, lines
from scripts.reproduce import compare, measure, replay, write
from scripts.study import ROOT, STUDY, sha

SEED = 724004


def credits():
    folder = ROOT / "data" / "rock"
    roles = json.loads((folder / "roles.json").read_bytes())["transfer"]
    case = next(row for row in lines(STUDY / "inputs.jsonl") if row["seed"] == SEED)
    by_id = {
        int(r["id"]): r
        for r in csv.DictReader(
            (folder / "sources.csv").read_text(encoding="utf-8-sig").splitlines()
        )
    }
    text = [
        "Ten rock drawings, ten copies each",
        "",
        "In the order of the input strip in Figure 8. The drawings were traced,",
        "scaled, packed and adapted to shared contours by Iver Finne. All 10",
        "records come from the Swedish Rock Art Research Archives (SHFA).",
        "Each credit below refers to both versions of this puzzle.",
        "",
    ]
    for i, n in enumerate(case["ids"], 1):
        if n not in roles:
            raise ValueError(f"Unknown transfer drawing {n}")
        row = by_id[n]
        text.extend(
            [
                f"{i:02}  {row['file']}  {row['name']}  {row['site']}",
                row["creator"],
                row["source_url"],
                f"{row['license']}  {row['license_url']}",
                "",
            ]
        )
    return "\n".join(text)


def make(dest):
    if dest.exists():
        raise FileExistsError("Use a new folder for the two drawings")
    attribution = credits()
    original, _, stats, svg, diff = replay(SEED)
    if diff:
        raise ValueError(f"Grown example changed {diff}")
    _, edited, result = measure(original, True)
    source = index(lines(STUDY / "sheets.jsonl"))["mix100", SEED, "both", "corrected"]
    changes = compare(source, edited)
    if changes:
        raise ValueError(f"Edited example changed {changes}")
    edited.update(
        seed=SEED,
        group="mix100",
        method="both",
        style="corrected",
        layout=stats["layout"],
        svg_sha256=sha(result.encode("utf-8")),
    )
    write(dest / "grown", stats, svg, {})
    write(dest / "corrected", edited, result, {})
    (dest / "CREDITS.txt").write_bytes(attribution.encode("utf-8"))
    print(
        "Successful openings",
        stats["robust"],
        "to",
        edited["robust"],
        "of",
        stats["gaps"],
    )
    print("Passing widths", stats["width"], edited["width"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/hundred"))
    make(p.parse_args().out)
