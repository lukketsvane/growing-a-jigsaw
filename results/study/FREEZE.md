# Frozen comparisons

The [input protocol](../../EXPERIMENT.md) fixes the questions and denominators.
`models.json` binds every rule, training seed, file digest and scoring pass.
`analysis.json` names the contrasts. The weights and choices here precede
scoring the six test groups. The sheet generator was already frozen in
[6bc83d8](https://github.com/lukketsvane/growing-a-jigsaw/commit/6bc83d8).

## Two primary differences

1. **Path minus point**, `fixed9`, before edits. For each sheet take the mean
   of runs 1441, 2557 and 7993 per arm. The two score networks have 22,165
   parameters each. They use identical inputs, optimiser, budgets, random
   seeds, base losses and area thresholds. The only active difference is
   the replacement of the raw margins with margins supported by a chain of
   disks and up to two final pixel steps. Both turn off the auxiliary
   12-of-15 path term. This isolates reachability in the area loss.
2. **Both minus shared**, `fixed9`, before edits. Use the same path network
   (1441) in every placement comparison. Use the same initial sites, 32
   angles with one common offset or only angle zero, an exact minimum cost
   assignment and the same continuous iteration limits. Three contact
   stages use 30, 35 and 22 iterations respectively, then 34 for refinement.
   The two predictors in `both` choose an assignment and price continuous
   motions. The `shared` control uses wall clearance and geometric penalties
   for the rim, distance to other material and conflicting requests. The
   strongest of eight matched refinements on development with a reference
   field (`disk-long`) set its coefficients. `other` is an additional tuned
   control with a separate random angular offset per job. It had a higher
   development score but offers a different candidate set. Report both.

The `initial` and `final` rows replace one stage at a time. Geometric
assignment includes its associated rim term throughout packing. The original
contact-only placement appears as `path-1441`. No method tries a second
starting configuration. The choice of field for the paper prioritises the
clean loss comparison over a search for the largest observed score.

## Secondary checks

* `distance` assigns the nearest shape. `corridor` is the strongest analytic
  assignment on the 48 development sheets. `samples` is the strongest simpler
  trained control from the two-sided point-sample trials. `area` uses dense
  area supervision. `sweep` integrates over uncertain area requirements.
  `repeat` adds propagation between encoder and decoder.
* `phase` and `guided` use the [phase equations](../../PHASE.md), respectively
  from an activator front and from the analytic corridor proposal. The
  settings are ours. `direct` uses 24 Adam updates at rate 0.035 on
  a half-resolution free score correction, with the path model’s area
  objective and no training. Its annealing schedule spans the 24 updates.
  Equal numbers of optimiser steps do not imply equal wall time.
* `placed-*` reuses exactly the same learned poses for several allocators.
  The five transfer groups use a single fixed seed for allocation.
  Only `corrected` permits a guarded edit of the exported geometry.
  The two main placement arms additionally record simulated translation.
* For a grid diagnostic compare the seed-1441 path and point scores on
  `fixed9` with the same radius 1.10, extra 0.28 and two tip steps.
  Report raw, connected and exported outcomes separately. Grid counts
  describe windows, with no inference based on independent windows.

All rates in the primary tables are unweighted means over sheets with
windows. A failed geometry contributes zero. Software and file errors must
be resolved. Intervals use the paired sheet bootstrap in the protocol.
The training logs in `fits.json` report development diagnostics. The
`certified` field there is a separate 12-of-15 sample check.

## Replay

From the repository root with the documented PyTorch environment installed,
use a new output directory. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.

```sh
python -m scripts.study --out work/study/all.jsonl
python -m scripts.estimates --plan results/study/analysis.json --results work/study/all.jsonl
```

Use `--practice 2` with a different output file for a two-sheet rehearsal
on development inputs. To resume a run add `--resume`. To distribute it,
give separate workers disjoint shards (`--shard 0 2` and `--shard 1 2`)
and distinct output files. Supply all result paths after `--results`.
Checksum comparisons assume the repository's LF line endings.
