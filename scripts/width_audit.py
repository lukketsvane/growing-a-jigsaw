"""Audit each width failure on the 100-piece transfer panel."""

import csv
from pathlib import Path

import numpy as np
import shapely as sh

from scripts.estimates import lines
from scripts.reproduce import replay
from scripts.study import STUDY
from seams.metrics import width_mask


def fail_rows():
    for r in lines(STUDY / "sheets.jsonl"):
        if (r["split"], r["trial"], r["style"]) != ("mix100", "both", "grown") or r[
            "width"
        ] == 100:
            continue
        _, b, stats, _, diff = replay(r["seed"])
        if diff:
            raise ValueError(f"Different cut {r['seed']}")
        for i in np.flatnonzero(~width_mask(b.faces)):
            f = b.faces[i]
            inner = sh.buffer(f, -0.125, quad_segs=12)
            core = sh.buffer(inner, -1.5, quad_segs=12)
            cover = sh.buffer(core, 3.5, quad_segs=12)
            rest = inner.difference(cover)
            yield dict(
                seed=r["seed"],
                face=i + 1,
                inset_components=sh.get_num_geometries(inner),
                core_components=sh.get_num_geometries(core),
                inset_mm2=inner.area,
                uncovered_mm2=rest.area,
                uncovered_fraction=rest.area / inner.area,
                tip_x=rest.centroid.x if not rest.is_empty else "",
                tip_y=rest.centroid.y if not rest.is_empty else "",
            )


def main():
    import argparse
    import sys
    from contextlib import nullcontext

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    target = parser.parse_args().out
    results = list(fail_rows())
    if not results:
        raise ValueError("Expected width failures in the recorded study")
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
    with (
        target.open("x", encoding="utf-8", newline="")
        if target
        else nullcontext(sys.stdout)
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=results[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
