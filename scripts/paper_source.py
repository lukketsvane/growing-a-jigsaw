"""Build the stand-alone XeLaTeX submission from an explicit list of files."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SOURCES = "abstract support field pose primary comparisons transfer example construction proof training discussion sources main"
FIGURES = "boats handover system positions paired retention narrow hundred radius"


def contents():
    yield "00README.json", PAPER / "00README.json"
    for name in SOURCES.split():
        yield f"{name}.tex", PAPER / f"{name}.tex"
    for name in FIGURES.split():
        yield f"fig/{name}.pdf", PAPER / "fig" / f"{name}.pdf"
    for style in ["Regular.ttf", "SemiBold.ttf", "Italic.ttf", "OFL.txt"]:
        file = f"fonts/CrimsonPro-{style}"
        yield file, PAPER / file
    yield "anc/sources.csv", ROOT / "data/rock/sources.csv"
    yield "anc/credits.txt", ROOT / "examples/hundred/CREDITS.txt"
    yield "anc/NOTICE.txt", ROOT / "NOTICE"


def build(out):
    files = {name: path.read_bytes() for name, path in contents()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "x") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, (2026, 12, 20, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
    with ZipFile(out) as archive:
        if set(archive.namelist()) != set(files) or archive.testzip() is not None:
            raise OSError("Archive verification failed")
    print(f"{out}   {len(files)} source files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
