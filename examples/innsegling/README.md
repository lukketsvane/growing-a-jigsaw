# Innsegling

A ship fits inside a four-legged animal from Vingen. Five people stand in the ship. Take the ship out and assemble it on its own. The empty animal is a complete puzzle too.

![A cobalt animal and a smaller orange ship with nine pale figures removed from their openings.](../../docs/assets/innsegling/opened.webp)

*Rendering from the cut geometry.* [Assembled](../../docs/assets/innsegling/full.webp) · [The ship on its own](../../docs/assets/innsegling/deck.webp) · [Detail](../../docs/assets/innsegling/macro.webp)

| Choose one SVG | Pieces | Width × height | Shared seams | Total line |
|---|---:|---|---:|---:|
| [The whole animal](01-complete-314.svg) | 314 | 568.10 × 550.04 mm | 833 | 22.35 m |
| [The ship on its own](02-ship-42.svg) | 42 | 329.97 × 136.68 mm | 79 | 3.93 m |
| [The animal with an uncut ship](03-solid-insert-273.svg) | 273 | 568.10 × 550.04 mm | 710 | 19.64 m |

Each file stands alone. The 314-piece file already includes the ship and the joint around it. Importing two files together would duplicate cuts. The blue paths represent shared seams. The single red line follows the perimeter. All coordinates are in millimetres. Keep all paths together at the recorded size. The files contain no machine settings. Check the stock, dimensions and a small sample with the workshop operator before any physical run. The line lengths include the outline and exclude travel moves.

## What was measured

We reconstructed the rounded SVGs from the linework and checked the number of faces, shared boundaries, open ends, duplicate segments and total area. The hull of the 42-piece ship matches the single-piece insert exactly at SVG precision. The piece index gives a point inside every piece, its parent drawing and its overlap with the placed target. Piece numbers start at one. Catalogue identifiers start at zero.

The four assemblies are the whole animal, the ship, the remaining 272 pieces and the version with a one-piece ship. Each passed the width test at 0.20, 0.25 and 0.30 mm simulated kerf. Each connected face must retain a connected core after another 1.5 mm inward offset. Expanding that core by 3.5 mm must cover the face left after the cut. For each of those kerfs, every nonempty proper group of pieces meets another piece by 0.5 mm and by 1.0 mm of common straight travel in the plane, in every direction tested by the angular interval algorithm. The reported counts of blocked pairs refer to isolated pairs. See [the full measurements](audit.json).

These are simulations. The model omits rotation, tilt, wear, surface friction and material variation. The example has no physical trial. The two-dimensional fit test says nothing about lifting a whole assembly unsupported.

## How it was made

Two archive silhouettes determine the outline and the ship. We chose the approximate places and orientations of 23 individual figures, then fitted them by clearance. The released neural field grew the surrounding faces in two regions. The program traced their shared boundary once, relaxed narrow passages, inserted curved joints, and tested each remaining direction of movement. A geometric search then changed selected seams. The printed colour bands follow distance to the two shores. The program kept the 23 landmark pieces unprinted. Their mean intersection over union is 95.2% against the fitted, smoothed targets. The original source drawings underwent adaptation. This is a designed example and is excluded from estimates of generalisation.

Iver Finne. Artwork and diagrams under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [credits](CREDITS.txt) identify every source tracing and its creator. The code and example weights are available under Apache 2.0 in [Growing a Jigsaw](https://github.com/lukketsvane/growing-a-jigsaw).

## Reproduce the example

From a source checkout with the dependencies in `pyproject.toml`, run the following commands. The first command uses the CPU and the published field weights. Allow several minutes. The second command reopens every cut file and runs the checks. The third produces the full-size colour plates separately.

```sh
python -m scripts.gallery work/passage --innsegling
python -m scripts.passage work/passage/passage work/cuts
python -m scripts.registration work/passage/passage work/ink
```

`print-animal.svg` and `print-ship.svg` match the full board and stand-alone ship respectively. Both contain an embedded raster at 12 pixels per millimetre, about 305 pixels per inch. Vector clips leave the landmark figures unprinted. Keep the artwork at 100% in the same orientation as the matching cut drawing. Each plate has zero bleed. A physical registration test must establish the alignment and whether the print process preserves the clear areas.

The geometry search can follow a different sequence of changes on another numerical library or platform. The archived SVGs and the checksums in `audit.json` identify this edition. The fixed seed is 41. The two final searches use seeds 487 and 491. The following optional example uses Blender 5.3 with Cycles. Add `--gpu` at the very end for a CUDA device. Use `full`, `deck` or `macro` in place of `opened` for the other camera positions.

```sh
python -m scripts.timber work/passage passage 6
blender -b --factory-startup -t 2 --python-exit-code 3 -P scripts/studio.py -- work/passage/passage opened work/open.png --width 2176 --aspect 1.26 --samples 20 --black
```
