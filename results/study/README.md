# What reaches the gap?

[Paper](../../docs/paper.pdf) · [Inputs and outcomes](../../EXPERIMENT.md) · [Model choices](FREEZE.md) · [Reproduction](../../REPRODUCE.md)

The [input protocol](https://github.com/lukketsvane/growing-a-jigsaw/commit/6bc83d8)
and the [fitted models and comparisons](https://github.com/lukketsvane/growing-a-jigsaw/commit/382e67e)
were published before test scoring. The study has 252 sheets, 1,116 distinct
placements and 4,896 outcomes. Seven sheets had no measurable openings.
The two failed exports belong to the unguided phase control on sheets
720006 and 720010. They count as zero.

## Primary comparisons

A pass requires **one** other piece in at least 75% of the marked area,
90% retention of the owner’s drawing and both pieces passing the digital
width test. We measure the exported paths before local edits.

| What changes | Control | Treatment | Gain in points | Paired 97.5% interval | Higher / equal / lower |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loss at fixed positions | Point 55.72% | Path 65.31% | 9.59 | 7.83 to 11.38 | 104 / 6 / 9 |
| Placement at fixed weights | Geometric 76.26% | Learned 81.16% | 4.91 | 2.75 to 7.10 | 73 / 15 / 31 |

We average the three fits of each loss within each sheet. Placement holds
the path fit at 1441. Each of the 119 eligible nine-piece sheets gets one
vote. We resample the paired sheets 20,000 times with seed 314159. The two
intervals account for the two primary comparisons. Both are conditional on
the selected weights and shape library. The 3,693 windows are nested in
sheets. A pooled fraction answers a different question.

### What changes between training and export?

The two fits below use seed 1441. The first column scores the raw grid.
The second requires a path from the interior. The third uses the final
polygons and checks the width of both pieces.

| Windows passing | Grid | Connected grid | SVG | Lost since connected grid | Gained since connected grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Point | 3,567 | 1,705 | 2,021 | 94 | 410 |
| Path | 3,371 | 2,593 | 2,366 | 364 | 137 |

Smoothing, the ink denominator and the width test can change the outcome.
A grid pass gives no guarantee about the SVG.

### Where a different method wins

Optimising a separate field on each sheet scored **68.25%** at fixed
positions. It gained 2.94 points over the three-fit path mean. On the first
24 sheets the median paired ratio of elapsed time was 25.8. The timed
comparison uses one trained path model (1441). The [timing records](timing.csv)
cover three interleaved runs per sheet and method, from poses to polygons.

Repeating a single rock figure nine times also favoured geometric placement
(78.7% against 77.7%). On the 16 mixed sheets of 100 pieces learned placement
scored 85.0% against 82.5%. All pieces passed the width test on 13 learned
sheets and all 16 geometric sheets. [Six pieces](width.csv) had a thin tip
near a corner. These comparisons are secondary. The same 40 tracings recur
in the two rock-art groups.

## Files

* [inputs.jsonl](inputs.jsonl) gives the cases. [models.json](models.json)
  binds the inputs, rules, checkpoints and schedules. [fits.json](fits.json)
  contains training diagnostics. [analysis.json](analysis.json) specifies
  how trials combine into estimates and contrasts.
* [sheets.jsonl](sheets.jsonl) has one record per combination of split,
  seed, trial and style. The endpoint is `robust / gaps` on sheets with
  gaps. `single` counts windows occupied by one neighbour, `intact` also
  checks owner retention, and `robust` adds both width tests. `width`
  counts passing pieces. `preserved` counts retained drawings.
* [estimates.csv](estimates.csv) reports group means. [differences.csv](differences.csv)
  reports method minus control in fractions. Multiply by 100 for percentage
  points. The `level` column distinguishes the two primary contrasts from
  descriptive 95% intervals.
* [windows.csv](windows.csv) pairs each fixed-position window with the
  grid and exported outcomes for each of two fitted networks.
* [refit.jsonl](refit.jsonl) records 720 additional outcomes after training
  the two allocation methods again on the same inputs. The mean gain was
  9.57 points on the same 119 sheets. This checks sensitivity to training
  variation. It adds no new test sheets. [refit.json](refit.json) records
  SHA-256 values for the frozen files, ordinary repeat and deterministic
  runs. The deterministic files are a separate reproducibility check.

Run `python -m scripts.check_study` from the repository root. It checks
the manifest and weights, rebuilds both primary tables and verifies the
window counts, timing pairs, width supplement and training repeat.
