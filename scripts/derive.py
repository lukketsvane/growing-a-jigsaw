"""Unpack the polygon benchmark and optionally recompute features and labels."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import argparse
import zipfile
import cv2
import numpy as np
from seams import labels, prepare
from seams.queries import join, read


def original(packed):
    """Expand repeated vertices and undo the change of units, without rounding."""
    with np.load(BytesIO(packed), allow_pickle=False) as z:
        a = dict(z)
    a["fv"] = a["fv"][a.pop("vertex")]
    scale = a.pop("scale").item()
    a["tv"] = a["tv"].astype(np.float64)/scale
    return a


def unpack(root, destination, split, limit=None):
    folder = destination/split
    folder.mkdir(exist_ok=True, parents=True)
    files = []
    with zipfile.ZipFile(root / f"{split}.zip") as z:
        for entry in sorted(z.namelist())[:limit]:
            name = Path(entry).name
            if name != entry or not name.endswith(".npz") or len(name) > 40:
                raise ValueError(f"Unexpected entry {entry}")
            f = folder/name
            if split == "context":
                f.write_bytes(z.read(entry))
            else:
                np.savez_compressed(f, **original(z.read(entry)))
            files.append(f)
    return files


def single(job):
    path, folder, split = job
    cv2.setNumThreads(1)
    qs, options, valid = labels.label(path, folder/"labels"/split/path.name)
    if prepare.features(path, folder/"features"/split/path.name) != (qs, options):
        raise ValueError("Generator mismatch")
    print(f"{path.stem}   {qs} openings   {options} moves   {valid} admitted", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--split", choices=("train", "pilot", "test", "context"),
                        default="test", nargs="+")
    parser.add_argument("--limit", type=int, help="Take only the first N records")
    parser.add_argument("--score", action="store_true", help="Recompute all labels and inputs")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Use a positive number of records")
    for split in args.split:
        boards = unpack(args.root, args.work/"boards", split, args.limit)
        print(f"Unpacked {len(boards)} {split} records", flush=True)
        if args.score and split != "context":
            for key in ("labels", "features"):
                (args.work/key/split).mkdir(exist_ok=True, parents=True)
            jobs = [(p, args.work, split) for p in boards]
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(single, jobs))
            q = join(args.work, split, len(boards))
            target = read(args.root/f"{split}.npz")
            take = np.isin(target.seed, [int(p.stem) for p in boards])
            subset = target.subset(take)
            q.save(args.work/f"{split}.npz")
            for key in ("seed", "opening", "valid", "x", "y"):
                a, b = getattr(q, key), getattr(subset, key)
                print(key, "exact" if np.array_equal(a, b) else "different")
                if key == "x":
                    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
                else:
                    np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    main()
