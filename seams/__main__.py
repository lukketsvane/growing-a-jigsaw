"""Turn black shapes on paper or transparent silhouettes into a shared SVG drawing."""
import argparse
import json
from pathlib import Path
import cv2
import shapely as sh
from threadpoolctl import threadpool_limits
from .design import make
from .drawing import plate_svg


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="jigsaw")
    parser.add_argument("paths", type=Path, nargs="+", help="Silhouette files or folders")
    parser.add_argument("-n", "--count", type=int, default=36, help="Number of pieces (36)")
    parser.add_argument("--width", type=float, default=180., help="Width in mm (180)")
    parser.add_argument("--height", type=float, help="Defaults to width for rectangular designs")
    parser.add_argument("--outline", type=Path, help="One filled shape defines the board instead")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--pattern", choices=("branches", "grown", "tabs"), default="branches")
    parser.add_argument("--highlights", type=int, default=None,
                        help="Up to this many reference pieces keep close to the drawing")
    parser.add_argument("--upright", action="store_true", help="Preserve input orientation")
    parser.add_argument("--inverse", action="store_true", help="Read white figures on black")
    parser.add_argument("--holes", choices=("fill", "reject"), default="fill")
    parser.add_argument("--weights", type=Path, help="Alternate field checkpoint")
    parser.add_argument("--refine", type=int, default=0,
                        help="Optional checks per gap for the separate letter ranker")
    parser.add_argument("-o", "--out", type=Path, default=Path("jigsaw.svg"))
    parser.add_argument("--force", action="store_true", help="Replace an earlier output of this name")
    parser.add_argument("--lines-only", action="store_true", help="Skip the colour plate and report")
    args = vars(parser.parse_args())
    out = args.pop("out")
    plate = out.with_suffix(".preview.svg")
    report = out.with_suffix(".json")
    only = args.pop("lines_only")
    force = args.pop("force")
    if out.suffix.lower() != ".svg":
        parser.error("Choose an output name ending in .svg")
    for dest in ([out] if only else [out, plate, report]):
        if any(f.resolve() == dest.resolve() for f in args["paths"]):
            parser.error("Choose a new output name to preserve the input")
        if dest.exists() and not force:
            parser.error(f"{dest} already exists. Choose a new name or pass --force.")
    cv2.setNumThreads(1)
    try:
        with threadpool_limits(limits=1):
            result = make(**args)
    except (OSError, ValueError, sh.errors.GEOSException, cv2.error) as error:
        parser.error(str(error))
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes(result.svg.encode("utf-8"))
    data = result.measurements
    print(f"{out}   {data['pieces']} pieces   {data['width_mm']:g} × {data['height_mm']:g} mm")
    print(f"{data['width']}/{data['pieces']} pass the simulated width screen. "
          "Check the actual material before making a full board.")
    if not only:
        sheet = plate_svg(result.board, result.faces, result.anchors)
        plate.write_bytes(sheet.encode("utf-8"))
        report.write_bytes((json.dumps(data, indent=2)+"\n").encode())
        print(f"Preview in {plate}. Measurements in {report}.")


if __name__ == "__main__":
    main()
