# Which piece can reach the gap?

This protocol covers the allocation network and learned placements. The earlier
[study of a fixed alphabet](PROTOCOL.md) used a different predictor. Its results
do not select an allocation model.

## What was fixed before measuring the test partitions

The input list, primary outcome, pairing, missing-data policy and comparisons
below precede test scoring. Development is still open when this list is made.
A second commit will record final model choices, parameter files and budgets
before scoring. This is a public analysis plan, not an external registration.

The command below needs the checkout and its ordinary dependencies. It builds no
puzzle and reads no model. The JSON Lines file in the release is authoritative.
The first three groups come from 72 generated drawings disjoint by generation
seed from the training and development libraries. The last column is the count
of sheets with at least one measurable recess.

```sh
python -m scripts.study_cases --out work/inputs.jsonl
```

| Group | Seeds starting at | Pieces | Sheets | Marked recesses | Eligible sheets |
|---|---:|---:|---:|---:|---:|
| fixed9 | 720000 | 9 | 120 | 3,693 | 119 |
| scale36 | 721000 | 36 | 36 | 4,193 | 36 |
| scale100 | 722000 | 100 | 24 | 7,493 | 23 |
| one9 | 723000 | 9 | 40 | 801 | 35 |
| mix100 | 724000 | 100 | 16 | 3,560 | 16 |
| coast36 | 725000 | 36 | 16 | 1,731 | 16 |

The generator assigns multiplicities before packing. Each method must account
for every marked opening even when it falls partly outside the board. The
window count is checked against the manifest. The seven sheets without windows
are 720119, 722020, 723017, 723034, 723035, 723036 and 723039. They contribute
to the export, width and fidelity results.

The first three groups use the same recipe as development with fresh seeds.
A sheet has one, two, three, five or as many distinct silhouettes as available
up to its piece count. The last choice has twice the probability of each of the
others. The length per piece is uniform from 19 to 39 mm. The independent
probability of requiring upright pieces is 0.13. The coast group uses the same
source, with curved boundaries and the area of a 177.8 mm square.

For transfer, [the shape list](data/rock/roles.json) separates 12 demonstration
motifs from 40 archive motifs, with [source credits](data/rock/sources.csv).
Each transfer motif is used alone once, repeated nine times on a 91.44 mm
square. Each block of four large sheets uses all 40 motifs, ten different
outlines on each sheet and ten copies of each. Blocks alternate free rotation
and upright orientation. These sheets measure transfer to a fixed collection
and share source art. They do not establish population-level performance on
new archaeological sites. Neither the gallery nor the transfer set supplies
training images.

## What counts

Read back the paths in the exported SVG. For a window to pass, one different
piece must occupy at least 75% of the full marked region. The source must retain
at least 90% of its placed outline by area. Both pieces must pass the width
test in [metrics.py](seams/metrics.py). An inset of 0.125 mm must leave a single
nonempty polygon. A further 1.5 mm inset must still leave one nonempty polygon.
Expanding that core by 3.5 mm must cover the first inset. The kerf is a modelling
assumption. This test cannot establish the break strength or fit of wood.

Compute the fraction of passes within each eligible sheet. Take their unweighted
mean within each group. A failed placement, allocation, trace, export or
readback scores zero, both here and for piece-level fidelity and width. Count
failures. Never drop failed cases, move the denominator to the successfully
traced subset, choose a seed after looking at the results, or pool the six
groups. Keep replay errors such as missing weights separate from design
failures. Resolve replay errors before reporting.

Secondary outcomes are mean per-sheet silhouette intersection over union,
fraction of the original area retained, target coverage, source-only retention,
width, and the number of openings that pass the occupancy test alone. Report
the share of sheets passing all width checks as well. This guards against
improving handovers by shrinking or sacrificing drawings. The optional
post-trace edits constitute a separate comparison. A simulated obstruction to
straight translation is distinct from a successful opening or a physical trial.

## Paired comparisons

1. **Fixed allocation.** Compare a learned field trained with a path of finite
   width against its matched pointwise ablation on the same poses. Compare
   also to the strongest geometry-only method and the strongest simpler
   learned baseline selected on development sheets. Give all of them the
   same tracing procedure. Include Euclidean assignment and phase growth
   as reference methods.
2. **Free placement.** Freeze the allocator. Compare learned placement with
   tuned geometric placement for the same drawings, multiplicities, initial
   sites, allowed orientations and number of continuous iterations. Report
   the original contact-only setting too. Separate changes in assignment
   from changes in the continuous objective. A search over multiple
   alternatives must be labelled and costed separately.

The primary group is fixed9, before any optional contour corrections. The
primary contrasts are the matched ablation in (1) and the equal-iteration
geometry control in (2). All additional controls, geometry edits, transfer
groups, stress tests, diagnostic plots and examples are secondary. We will
report the two primary contrasts even if another comparison looks better.
Candidate selection, including weights, thresholds and budgets, uses the
training and development data only. Log any post-freeze software repair and
replay affected groups without tuning on them.

For the primary comparison of training objectives, average the three fits
(seeds 1441, 2557 and 7993) within each sheet. Include the individual fits.
The placement comparison uses one fixed deployed allocator and fixed placement
weights, both chosen before evaluation. Compare paired differences, resampling
sheets with replacement 20,000 times with NumPy generator seed 314159. Use
central percentile intervals, 97.5% for each of the two primary differences
and 95% for descriptive estimates. These conditional intervals concern the
draw of boards given these libraries and fitted networks. They do not capture
training uncertainty beyond the displayed fits or dependence on a new library.
Keep the transfer results descriptive. Do not treat individual openings as
independent replicates.
