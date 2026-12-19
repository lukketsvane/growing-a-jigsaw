"""Cache training views. The files are derived only from the unassigned outlines."""
from pathlib import Path
import argparse
import cv2
import numpy as np
from seams.field import Atlas
from scripts.synthetic import read_layout


def make(source, folder, count=None):
    files = sorted(source.glob("*.npz"))[:count]
    if not files:
        raise ValueError(f"No packs at {source}")
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for i, f in enumerate(files):
        layout = read_layout(f)
        panel = Atlas(layout, dense=True)
        a = np.stack([panel.channels(j) for j in range(len(layout.targets))])
        if i == 0:
            x = np.lib.format.open_memmap(folder/"views.npy", mode="w+", dtype="int8",
                                          shape=(len(files), *a.shape))
        x[i] = a
        records.append(panel.coordinates_of(layout))
    x.flush()
    n = max(1, max(len(ids) for ids, _ in records))
    owners = np.full((len(files), n), -1, np.int32)
    sites = np.zeros((len(files), n, 15), np.int32)
    for i, (ids, xy) in enumerate(records):
        owners[i, :len(ids)] = ids
        sites[i, :len(ids)] = xy
    np.savez(folder/"labels.npz", owners=owners, sites=sites)
    print(source.name, x.shape, int((owners >= 0).sum()), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--sets", nargs="+", default=["train-3", "valid-3"])
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    for name in args.sets:
        make(args.root/"packs"/name, args.root/"tensors"/name, args.count)
