# Growing a jigsaw

*Iver Finne*

[Paper](https://lukketsvane.github.io/growing-a-jigsaw/paper.pdf) · [Draw a puzzle](https://lukketsvane.github.io/growing-a-jigsaw/) · [Inspect the 100-piece sheet](https://lukketsvane.github.io/growing-a-jigsaw/#hundred) · [Weights](weights) · [Reproduce the study](REPRODUCE.md)

A boat and its crew make one piece. Which neighbour gets the wood between
two sailors? We train a network to fill that gap with a connected part of
another piece. The training data contain silhouettes, with no finished
puzzles to copy.

![A raised-arm figure, its placement and the neighbour reaching between its legs](docs/assets/transfer.svg)

## Make a puzzle

Draw one shape or several in the [browser](https://lukketsvane.github.io/growing-a-jigsaw/). Choose **Paper**
to use the three networks from the study. Choose **Branches**, **Tabs**
or **Grown** to use the design model with a few highlighted pieces.
Your drawings stay on your device.

For a local copy use Python 3.11 and a CPU. From the repository root run

```sh
python -m pip install .
python -m scripts.grow examples/rock -n 36 --upright --seed 9 --out work/figures
```

Open `work/figures/preview.svg` to see the retained ink and missed openings.
`pattern.svg` contains the shared cut paths once in blue and the outer rim
once in red. `report.json` measures each opening from a fresh read of the
SVG. Replace `examples/rock` with your own SVG or PNG files. You can set
`--width` in millimetres, supply an `--outline`, or add `--corrected` for
a second pass over the shared edges. Use a fresh output folder.

## What the model changes

The paper tests whether a win should count if the piece cannot reach
the gap from its interior. With the positions fixed, adding that path
requirement to the training loss raises mean success from **55.7% to 65.3%**.
With one frozen allocator, learning where to place each drawing raises
success from **76.3% to 81.2%** over a geometric control. Both comparisons
use the same 119 eligible nine-piece sheets before local edits.

[All results](results/study) include the paired intervals, direct
optimisation, failed exports and transfers to 36 and 100 pieces.
Physical fit and recognition remain untested.

```sh
python -m scripts.reproduce
python -m scripts.check_study
```

The first command rebuilds [Figure 8](examples/hundred). The second
checks all 4,896 outcomes against the [frozen study](results/study/FREEZE.md)
and regenerates the estimates. The [full recipe](REPRODUCE.md) includes
training, placement, evaluation and the nine vector figures.

## Design examples

* [Innsegling](examples/innsegling) hides a 42-piece ship inside a 314-piece animal.
* [Farlei](examples/farlei) lets you turn groups of pieces and trace a single continuous line.
* [Ten drawings](examples/hundred) compares two cuts of a 100-piece sheet.

To try the first two with scissors, print the [two puzzle sheets on A4](https://lukketsvane.github.io/growing-a-jigsaw/puzzles.pdf)
or [A3](https://lukketsvane.github.io/growing-a-jigsaw/puzzles-a3.pdf).
Keep the [answer sheet](https://lukketsvane.github.io/growing-a-jigsaw/answers.pdf) separate.

The installed `jigsaw` command and `python -m seams` use the separate
[design model](weights/README.md). These examples use the styling options.

```sh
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

Serve the demonstration locally with
`python -m http.server 8431 --bind 127.0.0.1 --directory docs`
and open [localhost](http://127.0.0.1:8431/). The first drawing needs a
network connection to load the browser runtime.

## Sources and reuse

[Preprint source](paper) · [Protocol](EXPERIMENT.md) · [Dendritic growth](PHASE.md) · [Shape credits](data/rock/sources.csv) · [BibTeX](docs/citation.bib)

[Apache 2.0](LICENSE) covers original code and example weights.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers the paper
and original artwork. The 52 rock art silhouettes carry individual
[credits and source records](data/rock/sources.csv). See [NOTICE](NOTICE)
for changes and font licences.
