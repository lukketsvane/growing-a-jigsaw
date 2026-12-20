"""Bundle the same Python source and weights, plus instant examples for the demo."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import cv2
from resvg_py import svg_to_bytes
from seams.design import generate, domain, finish
from seams.shapes import read_shapes

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {key: f"rock/{key}.svg" for key in ("figure", "boat", "animal")}


def write_json(path, data):
    path.write_bytes((json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-only", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[9, 37])
    parser.add_argument("--only", choices=PRESETS, nargs="+", default=list(PRESETS))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    target = ROOT/"docs"/"assets"
    target.mkdir(exist_ok=True, parents=True)
    package = target/"engine.zip"
    with ZipFile(package, "w") as out:
        for folder in ("seams",):
            for f in sorted((ROOT/folder).iterdir()):
                if f.name == "__main__.py" or f.suffix not in {".npz", ".py"}:
                    continue
                name = f.relative_to(ROOT).as_posix()
                out.writestr(ZipInfo(name), f.read_bytes(), compress_type=ZIP_DEFLATED)
        for name in ("NOTICE", "LICENSE"):
            out.writestr(ZipInfo(name), (ROOT/name).read_bytes(), compress_type=ZIP_DEFLATED)
        for name, file in PRESETS.items():
            source = (ROOT/"examples"/file).read_bytes()
            (target/f"{name}.svg").write_bytes(source)
            png = svg_to_bytes(svg_string=source.decode(), width=768, dpi=96, skip_system_fonts=True)
            out.writestr(ZipInfo(f"{name}.png"), png, compress_type=ZIP_DEFLATED)
    print(package.name, sha256(package.read_bytes()).hexdigest(), flush=True)
    if args.engine_only:
        return
    for name in args.only:
        shapes = read_shapes([ROOT/"examples"/PRESETS[name]])
        for seed in args.seeds:
            board = generate(shapes, domain(304.8), 36, seed, upright=True, highlights=None, steps=145)
            for pattern in ("branches", "grown", "tabs"):
                result = (board if pattern == "grown" else
                          finish(board.board, board.anchors, seed, pattern))
                print(name, pattern, seed, result.measurements["width"], flush=True)
                write_json(target/f"{name}-{pattern}-{seed}.json", result.display())


if __name__ == "__main__":
    main()
