# Learning to grow jigsaws from silhouettes

Iver Finne

[PDF](../docs/paper.pdf) · [Interactive Figure 8](https://lukketsvane.github.io/growing-a-jigsaw/#hundred) · [Protocol](../EXPERIMENT.md) · [Results](../results/study) · [Reproduction](../REPRODUCE.md)

The paper asks which parts of an outline a neighbour can occupy while
staying connected to its own interior. The controls hold the initial
placement fixed or the allocator fixed. The evaluation uses exported SVGs.

## Build

Run XeLaTeX twice on `main.tex` here. The nine vector figures are included.
For a source archive without the Git checkout, run
`python -m scripts.paper_source --out work/paper.zip` at the repository root.
It includes the fonts, their licence, the source records for the adapted
drawings and the compiler setting in `00README.json`.

## Follow a figure back to its measurements

| Figure | Source | Data |
| --- | --- | --- |
| 1. Two boats | [boats.py](boats.py) | Two poses, fixed window |
| 2. A route to the root | [handover.py](handover.py) | Development sheet 820015 |
| 3. Allocation network | [machine.py](machine.py) | [Network](../scripts/network.py) and [loss](../scripts/survival.py) |
| 4. Placement | [actions.py](actions.py) | Three gallery drawings outside the test set |
| 5. Paired outcomes | [paired.py](paired.py) | [Sheet results](../results/study/sheets.jsonl) |
| 6. Grid and export | [retention.py](retention.py) | [Windows](../results/study/windows.csv) |
| 7. A tip near a corner | [transfer.py](transfer.py) | [Width audit](../results/study/width.csv) |
| 8. A hundred pieces | [transfer.py](transfer.py) | [Two SVG files](../examples/hundred) |
| 9. Margin perturbations | [radius.py](radius.py) | [Window margins](../results/study/windows.csv) |

For a complete rebuild run `python -m paper.rebuild` with the paper
dependencies installed. [Crimson Pro](fonts/CrimsonPro-OFL.txt) uses
the SIL Open Font License. The manuscript and original illustrations
are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The adapted silhouettes retain their [individual credits](../data/rock/sources.csv).
