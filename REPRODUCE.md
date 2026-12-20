# Reproducing the paper

The [preprint](docs/paper.pdf) uses one version of the code, one set of
weights and one list of test sheets. Run commands from the repository root.
Python 3.11 and a CPU suffice to draw a new puzzle, regenerate the paper’s
100-piece example, audit the tables and redraw the figures.

## Start here

```sh
git clone https://github.com/lukketsvane/growing-a-jigsaw.git
cd growing-a-jigsaw
python -m pip install .
python -m scripts.reproduce
python -m scripts.check_study
```

The first command after installation builds the first upright 100-piece
rock-art sheet in Figure 8. It compares the placement digest, window counts
and measured areas with the recorded row. Look in
`work/724004-both-grown` for `pattern.svg` and `report.json`.
Expect **204 of 240** openings and **100 of 100** passing widths. The audit
checks the 252 inputs, model checksums, 4,896 outcomes, tables, timings,
3,693 paired windows and the separate training repeat without fitting a model.

Use a new output directory each time. These two examples reproduce both
versions of Figure 8 and one small sheet for the point-versus-path comparison.

```sh
python -m scripts.hundred --out work/hundred
python -m scripts.reproduce --seed 720000 --method path-1441 --out work/path
python -m scripts.reproduce --seed 720000 --method point-1441 --out work/point
```

## Bring a drawing

Supply one or more files, or a folder of SVGs and PNGs. Convert text to
paths. Draw a dark silhouette on white or use an opaque silhouette against
transparency. Each connected shape needs at least one piece. The reader
fills holes and filters small specks. Give the sheet room for narrow strokes.

```sh
python -m scripts.grow examples/rock -n 36 --upright --seed 9 --out work/figures
python -m scripts.grow examples/rock/boat.svg --width 180 -n 21 --seed 9 --corrected --out work/boats
python -m scripts.grow examples/signs --outline examples/outlines/stone.svg --width 254 -n 41 --out work/stone
```

Open **preview.svg**. Navy shows the ink kept by its owner. Pale red marks
a failed opening. **pattern.svg** contains only cut lines in millimetres.
**report.json** gives each opening’s owner, strongest neighbour, occupied
fraction and retained ink. The default width is 304.8 mm. Use `--height`
for a rectangle or give `--outline` one closed contour. Choose `--upright`
to fix the orientation. Omit it to permit rotation.

| `--method` | Placement | Allocation |
| --- | --- | --- |
| `point` | Contact packing | Point control, 1441 |
| `path` | Same as point | Disk paths, 1441 |
| `geometric` | Geometric assignment and refinement | Disk paths, 1441 |
| `learned` (default) | Learned assignment and refinement | Disk paths, 1441 |

Keep the files, seed, size and orientation fixed to compare two rows.
`--corrected` enables local seam edits after growth. The primary tests omit
this switch. Supply `--weights` with a directory of original study files to
check a separate download. The [live drawing tool](https://lukketsvane.github.io/growing-a-jigsaw/)
uses the learned row in **Paper** mode with upright drawings. Its three other
styles use the design model. A digital pass cannot establish physical fit,
strength or recognition.

## Read the measurements

```sh
python -m scripts.estimates --plan results/study/analysis.json --results results/study/sheets.jsonl --out work/tables
python -m scripts.width_audit --out work/tips.csv
```

The paper reports means of sheet rates. [Results](results/study) explains
each column and contrasts the point model with the trained path model.
[Figure 8 online](https://lukketsvane.github.io/growing-a-jigsaw/#hundred)
lets you inspect any of the 240 windows at the original SVG coordinates.

## Rebuild the figures and PDF

```sh
python -m pip install ".[paper]"
python -m paper.rebuild
cd paper
xelatex -no-shell-escape -halt-on-error main.tex
xelatex -no-shell-escape -halt-on-error main.tex
cd ..
```

The nine PDF figures ship with the source, so only XeLaTeX is needed to
typeset the existing manuscript. It uses a full TeX distribution, Latin
Modern Math and the bundled Crimson Pro files. The [drawing records](data/rock/sources.csv)
identify the source of each adapted silhouette. To reproduce the website
illustrations and browser weights, run `python -m scripts.hundred_views`
and `python -m scripts.build_demo --paper-only`. They update files under
`docs/assets`.

## Repeat the evaluation

The direct optimisation and phase controls require PyTorch. The reference
environment used Python 3.11, PyTorch 2.14.1+cu126, NumPy 1.26.4, SciPy
1.17.0, OpenCV 4.11.0 and Shapely 2.1.2. Install a PyTorch build compatible
with your device. For the timing comparison use one OpenMP and BLAS thread
(`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`). The timing study used a
shared host with an AMD EPYC 7543P CPU. Elapsed times depend on the machine.

```sh
python -m scripts.study --practice 2 --out work/practice.jsonl
python -m scripts.study --out work/study/all.jsonl
python -m scripts.estimates --plan results/study/analysis.json --results work/study/all.jsonl --out work/recomputed
python -m scripts.per_gap --root work/study/layouts/6e0ea44b936382da/base --split fixed9 --model pixel=weights/study/arm-point-1441.npz path=weights/study/arm-clean-1441.npz --disk 1.10 --extra .28 --tip 2 --out work/recomputed/windows.csv
python -m scripts.speed --out work/recomputed/timing.csv
```

The full pass is CPU intensive. Use `--resume` with the same study output
if interrupted. See the [frozen protocol](results/study/FREEZE.md) for
sharding. The [data manifest](results/study/inputs.jsonl) is authoritative.
Rebuild it with `python -m scripts.study_cases --out work/inputs.jsonl`.
Use LF line endings for byte comparisons. Numerical libraries may move
polygon vertices slightly. In that case the replay reports a different
digest and flags it for review.

## Train the allocator

The generator draws 512 training sheets and 48 development sheets from
disjoint shape libraries. All use nine pieces. Build the two corridor
channels and the pixel-area intersections before fitting the network.

```sh
python -m scripts.synthetic --split train --count 512 --side 3 --jobs 2
python -m scripts.synthetic --split valid --count 48 --side 3 --jobs 2
python -m scripts.tensors
python -m scripts.plan --corridor
python -m scripts.integrals
python -m scripts.train_routes --trials arm-clean arm-point --seeds 1441 2557 7993 --steps 1800 --batch 16 --report 300 --graph --out work/routes
```

The reference fits used CUDA graphs and bfloat16 on an RTX A4500.
For CPU training replace `--graph` with `--device cpu`. For a quick
functional test, use `--steps 3 --batch 2 --seeds 1441` and a fresh
output folder. The frozen weights remain in `weights/study`.

A repeat of the original CUDA run matched two of six checkpoints byte for
byte. Its estimated gain was 9.57 percentage points. For a reproducible
alternative add `--deterministic` and choose a new output folder. Four
runs with deterministic kernels agreed on all six checkpoint digests on
the same software and GPU, including a rebuild from the input generator.
Check [refit.json](results/study/refit.json) for the three sets of hashes.
That setting can reject operations on unsupported systems. It does not
reconstruct the original nondeterministic run.

To evaluate new fits on the cached fixed placements created above, use

```sh
python -m scripts.bench --root work/study/layouts/6e0ea44b936382da/base --sets fixed9 --styles grown --skip-motion --out work/refit.jsonl --rules path-1441=work/routes/arm-clean-1441.npz path-2557=work/routes/arm-clean-2557.npz path-7993=work/routes/arm-clean-7993.npz point-1441=work/routes/arm-point-1441.npz point-2557=work/routes/arm-point-2557.npz point-7993=work/routes/arm-point-7993.npz
python -m scripts.check_study --refit work/refit.jsonl
```

## Train the placement models

Collect 2,048 synthetic outcomes from the frozen development network
`both-easy-1441`. The placement networks learn from 1,792 of these
outcomes. The final 256 are reserved for validation.

```sh
python -m scripts.observe --checkpoint weights/study/both-easy-1441.npz --count 2048 --jobs 2
python -m scripts.placement --make --steps 2000 --nets 2x64 --seeds 1441 --device cpu --out work/initial
python -m scripts.recover_poses
python -m scripts.potential --make --checkpoint weights/study/both-easy-1441.npz --steps 2000 --nets 2x64 --seeds 1441 --device cpu --out work/energy
```

The output in each folder is `site-2x64-1441.npz`. The corresponding
released files are `site-initial-1441.npz` and `site-energy-1441.npz`.
The [weight guide](weights/README.md) maps the other names. For a test
of the source tree, install `python -m pip install ".[test]"` and run
`python -m pytest -q`. Training tests require PyTorch.
