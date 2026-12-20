# Learning which neighbour fills the gap

This study is separate from the experiment in PROTOCOL.md. That experiment
starts with 100 pieces that already tile the board. Here we start with the
input shapes, before a single seam has been drawn. The new network predicts
an ownership score at every candidate location. The allocator trains on input drawings alone. A separate pose experiment
uses measured outcomes from a frozen allocator and a vector verifier.

## Development

An advance pilot uses 800 updates at batch size 6 on 512 synthetic layouts.
The first screen compares the full set in scripts/train_field.py using 1800
updates of 16 boards each and seed 1441. Use the same board sequence and
evaluate every 300 steps. Compare the final step of each treatment.
The small validation split contains 48 layouts of nine shapes from a
different procedural library. Treat those layouts as development data for
all choices, including scoring rules, contour tracing and baseline strengths.

All comparisons that lead to model selection must use the final polygons.
Measure the proportion of negative strokes with at least 75% of their full
area held by a single other piece. Areas outside the board still count in
the denominator. Also measure mean target IoU, piece width-screen failures,
time and failures of partition construction. A score before cleanup measures
an intermediate prediction. Always keep it separate from the result after
cleanup. Compare the trade-off between gap completion and damage to the
drawing under a common projection. Include the same architecture without
stroke targets and with independent exclusion in the comparison.

This is an experimental log. A separate frozen protocol will specify the
final comparisons, diagnostic measures, seeds and test families before final
evaluation. Development images used for web design cannot serve as blind
proof of generalization to new shapes.

## Simultaneous support

A gap succeeds on the training grid only if enough original material can be
reached from the source and enough negative space can be reached from one
other drawing. At an ambiguous pixel no drawing gets a strict win. This
convention makes it possible to give one perturbation that removes *all*
removable wins without adding any. The resulting formula counts surviving
claims under bounded errors without fixing the winning neighbour in advance.
See [the derivation](paper/certificate.tex) and [the independent small-grid
oracle](tests/test_certificate.py).

With the square synthetic packs and corridor inputs already prepared, run

```bash
python -m scripts.integrals
python -m scripts.train_routes --out work/survival --graph --trials risk-point risk-local risk risk-clean --seeds 1441
python -m scripts.per_gap --split valid-3 --model point=work/survival/risk-point-1441.npz risk=work/survival/risk-1441.npz --out work/survival/dev.csv
```

Omit `--graph` on CPU. The CSV follows each window through the grid, a
connected support test, and the final SVG. Each score is in units of its
own representation. The grid guarantee does not apply to a traced polygon.
The arm length, feature width, material and cutting process still matter.
The `certified` training-log column is an older 12-of-15 donor diagnostic.
Use `routed` in the CSV for the paired area test, and `success` for the
separate export measurement.
