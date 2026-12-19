# Protocol for the independent board comparison

This local protocol records design choices before scoring the 64 new boards.
It is an internal experiment record. No external preregistration is claimed.

The task starts with a polygon partition, target polygons and open spaces
marked on them. The 100-piece letter layouts originate in the earlier IVER
experiments. There are 25 copies of each letter and 175 marked spaces on
each board. All lengths are in millimetres. Neither glyph names nor absolute
positions are given to the ranking network.

| Use | Layout seeds, inclusive | Boards |
|---|---|---:|
| Train | 61200 to 61295 | 96 |
| Develop and select | 61312 to 61327 | 16 |
| Evaluate once frozen | 118400 to 118463 | 64 |

One cycle of eight layouts uses squares with sides 304.8 and 250, a
320 × 250 rectangle, a 280 × 330 rectangle, squares with sides 304.8, 210 and
304.8, then a 380 × 280 rectangle. We preserve these counts when we resample
the evaluation boards. This is generalization to arrangements of four familiar
shapes. Other shapes are a separate transfer experiment.

## Training and selection

We used the development set while designing proposals and features.
The code in commit 0027e6e defines the fixed candidate generator,
auditor, input features and score. Use the same candidate set and one
verification per failed opening for every ordering in the primary comparison.
Include failed attempts and openings without candidates.

Run the initial 12 training treatments in scripts/train.py at 2,400 updates
of 32 queries each for each of seeds 271, 811 and 1879. Compare expected
scores on development boards. Additional experiments may use the same
training and development splits before model freeze. Log those separately.
Use the highest mean development score across the three training seeds,
preferring the model with fewer parameters for scores within 0.0005 of the
largest mean. Package the first training seed of the selected architecture.
If a reproducibility check identifies an implementation bug, disclose it and
repeat all affected comparisons.

## Analysis

The primary contrast is the paired difference in board mean value between
the released ranker and the geometric proxy in seams/features.py. Its formula
is given in program.md. Estimate the 2.5th and 97.5th percentiles over 20,000
paired bootstrap draws within size groups with random seed 12603. Report the
other two initializations separately. Include first, random and best-in-list
orderings, absolute success and the number of unserviceable queries. These
are measurements of geometric edits. They do not measure recognition or
puzzle difficulty.

Separately, visit openings in their input order, regenerating proposals after
each accepted edit. Evaluate the before and after counts and overlaps, and
repeat with additional checks per opening. Audit validity, connected faces,
holes and area of every output. Compare the earlier unrestricted raster
exchange only as context because its constraints and feasible set differ.
Report any failures, including designs with no feasible edits.
