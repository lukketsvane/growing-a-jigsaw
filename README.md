# Growing a jigsaw

*Iver Finne*

Draw the figure on the left. When the pieces meet, who gets the space
between its feet? The network learns to give that space to one neighbour
that can reach it. It trains on silhouettes, with no finished puzzles to copy.

![A raised-arm figure, its placement and the neighbour reaching between its legs](docs/assets/transfer.svg)

[Method](FIELD.md) · [Weights](weights/README.md) · [Rock art sources](data/rock/sources.csv) · [Earlier experiment](PROTOCOL.md)

## Make a puzzle

Start with Python 3.11 or 3.12. A CPU is enough. From the project folder run

```sh
python -m pip install .
python -m seams examples/rock -n 36 --width 304.8 --upright --seed 9 -o rock.svg
```

Open **rock.preview.svg** to see the pieces. **rock.svg** contains one copy
of each shared edge in blue and the outer boundary in red. **rock.json**
records the dimensions in millimetres, piece count, path length and checks.
The program reads back the line drawing and counts the enclosed regions.
These are digital checks. A successful export does not establish physical fit.

Give it a folder of SVGs or PNGs, a single sketch or several files. Use
dark marks on white or transparency. Disconnected marks become separate
motifs. Holes fill in unless you choose `--holes reject`. Thin or long
features can change during packing and smoothing. Try a different seed or
a larger board if a drawing has little room.

```sh
python -m seams examples/rock/boat.svg --pattern tabs --width 180 -n 21 -o boats.svg
python -m seams examples/signs --outline examples/outlines/stone.svg --width 254 -n 41 -o stone.svg
```

- `--width` and `--height` set a rectangle. A custom outline supplies its
  own aspect ratio and is traced at finite resolution.
- `--highlights 4` keeps up to four pieces close to the drawing, shown in
  blue. Use `--highlights 0` to let every piece grow freely.
- `--pattern tabs` adds rounded joints where both sides pass the geometric
  tests. These joints are a separate operation after inference.
- `--seed` changes the arrangement. Use `python -m seams --help` for details.

## How it works

1. [Fit](seams/pack.py) scaled silhouettes inside the outline. Mark strokes
   that reach into their recesses.
2. [Score](seams/predict.py) each candidate piece with the same small
   convolutional network. A piece can win a neighbour’s recess without
   anyone specifying its identity in advance.
3. [Train](scripts/routes.py) on paths of overlapping footprints. A distant
   patch that cannot reach the rest of the piece earns no route credit.
4. [Project](seams/competition.py) competing scores onto a partition. Clear
   isolated fragments, regrow from the interiors and trace each seam once.
5. [Measure](scripts/inspection.py) a fresh read of the exported SVG. The
   training grid and final polygons have different error modes.

For the development protocol and research questions see [FIELD.md](FIELD.md).
The [multiphase reconstruction](PHASE.md) is a separate comparison. The
[letter study](PROTOCOL.md) tests edits on existing puzzles.

## Reproduce the development model

Use the repository root and install a compatible PyTorch build for your
device. Training used PyTorch 2.14.1 with CUDA 12.6. Inference uses NumPy.
The following commands generate the training drawings and run one trial.

```sh
python -m scripts.synthetic --split train --count 512 --side 3 --jobs 2
python -m scripts.synthetic --split valid --count 48 --side 3 --jobs 2
python -m scripts.tensors
python -m scripts.plan
python -m scripts.train_routes --trials bid-strong --seeds 1441 --steps 1800 --batch 16 --report 300
python -m scripts.bench --out work/check.jsonl --rules distance bridge/1 learned=work/routes/bid-strong-1441.npz
```

On CPU use `--device cpu`. For a quick training check use `--steps 3 --batch 2`
and a separate `--out work/smoke`. Seeded training can still differ across
hardware and library versions. Reuse the published weights for exact inputs
to the geometry pipeline.

To run the tests, install `python -m pip install ".[test]"` and use
`python -m pytest -q`. Tests of the learning rule require PyTorch.
Run `python -m http.server 8431 --bind 127.0.0.1 --directory docs` to try
the drawing demo locally at [localhost](http://127.0.0.1:8431/).
The first custom drawing fetches the browser runtime. Drawings stay on
your device.

## Reuse

[Apache 2.0](LICENSE) covers original code and example weights.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers the paper
and original artwork. The 52 rock art silhouettes carry individual
[credits and source records](data/rock/sources.csv). See [NOTICE](NOTICE)
for changes and font licences.
