# Ten drawings, a hundred pieces

[As grown](grown/pattern.svg) · [After 23 edits](corrected/pattern.svg) · [The drawings and their makers](CREDITS.txt)

Ten rock figures each appear ten times on a 304.8 mm square.
The same figure can have a different neighbour between its feet every
time it appears. Look for an outstretched arm or the recess above a boat.
The two files differ only in the way the pieces share their edges.

| 724004 | As grown | After edits |
| --- | ---: | ---: |
| Pieces counted from SVG | 100 | 100 |
| Openings that pass all tests | 204 / 240 | 227 / 240 |
| Pieces retaining at least 90% of the drawing | 97 | 97 |
| Pieces passing the digital width test | 100 | 100 |
| Total line length including rim | 9.609 m | 9.803 m |

A pass requires one neighbour to occupy at least three quarters of the
marked opening. The owner must retain at least 90% of its drawing. Both
pieces must pass the [width test](../../EXPERIMENT.md#what-counts).
Thirteen openings still fail after editing. No previous pass was lost.

This is the first upright sheet in the mixed rock-art group of the study.
Its success rate describes one example. The [group results](../../results/study)
give each of the 16 sheets equal weight. The measurements concern digital
outlines. Physical fit and strength remain untested.

## Rebuild both drawings

From the repository root with the [CPU dependencies](../../REPRODUCE.md)
installed, choose an unused output folder.

```sh
python -m scripts.hundred --out work/hundred
```

Each folder contains the shared paths once in blue and the outer rim once
in red, plus a JSON file with measurements and the SHA-256 of the SVG.
Coordinates use millimetres. Keep [CREDITS.txt](CREDITS.txt) with the drawings.
