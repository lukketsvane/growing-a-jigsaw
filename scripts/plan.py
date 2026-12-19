"""Cache geometric proposals in the same order as the training views."""
from pathlib import Path
import cv2
import argparse
import numpy as np
from seams.field import Atlas
from seams.bridges import plan
from scripts.synthetic import read_layout


def make(source, folder, corridor=False):
    files = sorted(source.glob("*.npz"))
    folder.mkdir(exist_ok=True, parents=True)
    for i, f in enumerate(files):
        layout = read_layout(f)
        panel = Atlas(layout, dense=True)
        a = np.stack(list(plan(layout, panel, 2 if corridor else 1)))
        if i == 0:
            bids = np.lib.format.open_memmap(folder/("corridor.npy" if corridor else "prior.npy"), mode="w+", dtype="int8",
                                              shape=(len(files), *a.shape))
        bids[i] = a
    bids.flush()
    print(source.name, bids.shape, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--sets", nargs="+", default=["train-3", "valid-3"])
    parser.add_argument("--corridor", action="store_true")
    args = parser.parse_args()
    for name in args.sets:
        make(args.root/"packs"/name, args.root/"tensors"/name, args.corridor)
