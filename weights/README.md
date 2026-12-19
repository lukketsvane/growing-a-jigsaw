---
license: apache-2.0
tags:
- computational-geometry
- shape-generation
- pytorch
- numpy
---

# Growing a jigsaw

Iver Finne

[Code and examples](https://github.com/lukketsvane/growing-a-jigsaw) · [Training](https://github.com/lukketsvane/growing-a-jigsaw#reproduce-the-development-model)

## Use the weights

The [field checkpoint](https://github.com/lukketsvane/growing-a-jigsaw/raw/main/seams/field.npz)
is bundled with the Python package. Use the local file supplied with the code,
or give `--weights` the path to your copy.

```sh
git clone https://github.com/lukketsvane/growing-a-jigsaw.git
cd growing-a-jigsaw
python -m pip install .
python -m seams examples/rock -n 36 --width 304.8 --upright --seed 9 -o rock.svg
```

Read the line drawing in `rock.svg`, the coloured preview in `rock.preview.svg`
and the measurements in `rock.json`. All coordinates in the drawing are in
millimetres. See [the README](https://github.com/lukketsvane/growing-a-jigsaw)
to use your own drawings and shapes.

## Model

The current development checkpoint is `bid-strong`, seed 1441. Each of
the 22,165 weights and biases is shared across the candidate pieces. A
convolutional network predicts a local score correction to a geometric
proposal. It takes raster fields for a shape, its competitors, the board
and the requested negative space. The highest score wins each location.
An independent algorithm then cleans up disconnected regions, smooths
seams and traces a planar subdivision. The weights alone do not produce
a valid puzzle.

The training set consists of 512 procedural boards of nine pieces each.
It contains neither completed puzzles nor the rock art shown on the page.
The development set has 48 other layouts. Training uses 1,800 AdamW updates
with batches of 16. The published file stores NumPy arrays, with no pickled
objects, and runs on a CPU. Use the repository code for preprocessing and
inference. PyTorch is only needed for training or reading as a PyTorch model.

The optional [ranker](https://github.com/lukketsvane/growing-a-jigsaw/raw/main/seams/ranker.npz)
is a separate 1,099-parameter predictor trained on proposed local edits for
a four-letter study. It runs only if you request `--refine` with a positive
budget. Do not pass it as the field checkpoint.

## Limitations

The model may lose a narrow stroke or close a recess, especially near an
outer edge. The browser demonstration highlights a few pieces by preserving
their reference contours in a separate geometric step. Exports can fail if
a design is too crowded. There is no guarantee of exact reconstruction,
physical interlock, fit or suitability for fabrication. No material tests
are implied.

## SHA-256

| File | Digest |
| --- | --- |
| field.npz | `c079b30312ec489709731faa4470669bc686ce6e28abbe939ccb540df72642cd` |
| ranker.npz | `064a98a7f245d14394d172dbccc9c64cf9a519a411d73151531019b25c5cf580` |

Original code and both example weights are available under Apache 2.0.
The training protocol, ablations and independent SVG checks are in the
[research repository](https://github.com/lukketsvane/growing-a-jigsaw).
