---
license: apache-2.0
tags:
- computational-geometry
- shape-generation
- pytorch
- numpy
---

# Growing a jigsaw

Iver Finne · [Paper](https://lukketsvane.github.io/growing-a-jigsaw/paper.pdf) · [Try it](https://lukketsvane.github.io/growing-a-jigsaw/) · [Source](https://github.com/lukketsvane/growing-a-jigsaw) · [Training](https://github.com/lukketsvane/growing-a-jigsaw/blob/main/REPRODUCE.md)

Give the model one drawing or a set of silhouettes. It places each
drawing on a sheet, allocates the space between them and traces their
shared boundaries. The exported SVG contains one copy of each seam.

## Use the three paper models

The public checkout contains the original weights. A CPU is enough.

```sh
git clone https://github.com/lukketsvane/growing-a-jigsaw.git
cd growing-a-jigsaw
python -m pip install .
python -m scripts.grow examples/rock -n 36 --upright --seed 9 --out work/figures
python -m scripts.reproduce
```

The first example accepts your own folder of SVG or PNG drawings.
Open `work/figures/preview.svg` to inspect the result.
The last command rebuilds the [100-piece example](https://github.com/lukketsvane/growing-a-jigsaw/tree/main/examples/hundred)
in Figure 8. For an independent download pass `--weights` to
`scripts.grow` with the directory containing the three files below.
Each file is a NumPy archive read with `allow_pickle=False`.
The release uses Python 3.11. PyTorch is needed for training.

| File in [weights/study](https://github.com/lukketsvane/growing-a-jigsaw/tree/main/weights/study) | Parameters | Role |
| --- | ---: | --- |
| `site-initial-1441.npz` | 6,788 | Scores each possible placement before assignment |
| `site-energy-1441.npz` | 7,108 | Refines the poses from local samples around openings |
| `arm-clean-1441.npz` | 22,165 | Scores the material each piece can reach |

[Checksum manifest](https://github.com/lukketsvane/growing-a-jigsaw/blob/main/results/study/models.json) · [Training diagnostics](https://github.com/lukketsvane/growing-a-jigsaw/blob/main/results/study/fits.json) · [Study outcomes](https://github.com/lukketsvane/growing-a-jigsaw/tree/main/results/study)

The allocator applies one network to every candidate piece. It takes 12
input channels and produces a residual score added to a geometric
proposal. The loss tests whether a connected path supports a high score
in a recess. A geometric algorithm traces shared edges after inference.
Both placement networks have two 64-unit hidden layers and four outputs.

## Training and evaluation

The allocator uses 512 synthetic sheets of nine pieces each. The 48
development sheets have a disjoint shape library. The placement models
learn from 1,792 synthetic layouts scored with a development allocator,
with another 256 for validation. No rock art, finished jigsaws or
commercial puzzle designs enter training.

On 119 eligible nine-piece sheets, the average over three path fits was
65.31% against 55.72% for the matched point fits. With the path fit at
seed 1441, learned placement scored 81.16% against 76.26% for geometric
placement. A pass requires one neighbour in 75% of the marked area,
90% retention of the owner's drawing and sufficient width on both sides.
These results use the paths read back from SVG before optional edits.

## Other weights

* `arm-clean` and `arm-point` at seeds 1441, 2557 and 7993 are the paired
  path and point fits. The primary analysis averages the three per sheet.
* `both-easy` is the sampled path control and the teacher used for the placement models.
  `area-plain` is the area control. `disk-taper` varies the area thresholds.
  `flood-thin` adds propagation to the network.
* The [artist model](https://github.com/lukketsvane/growing-a-jigsaw/blob/main/seams/field.npz)
  uses `bid-strong`, seed 1441. It is the default in `python -m seams`.
  The browser uses it in Branches, Grown and Tabs modes. Choose Paper
  to use learned placement and the disk-path network without further edits.
* The [ranker](https://github.com/lukketsvane/growing-a-jigsaw/blob/main/seams/ranker.npz)
  is a separate 1,099-parameter predictor for optional edits in a
  four-letter study. It runs in the design command with `--refine`.

## Limits and licence

Narrow strokes can disappear. A hole can close. The largest tested sheet
in the main study has 100 pieces. Some transfers favour geometric placement.
All pieces passed the width test on 13 of 16 learned mixed rock-art sheets
and on all 16 geometric ones. Digital tests cannot predict breakage,
interlock in wood, difficulty or how people recognise shapes.

Original software and weights use Apache 2.0. The paper and the attributed
drawings use CC BY 4.0. [Source records and changes](https://github.com/lukketsvane/growing-a-jigsaw/blob/main/data/rock/sources.csv)
accompany the adapted Swedish Rock Art Research Archives silhouettes.
