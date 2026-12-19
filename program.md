# Which neighbour should grow?

We adapt [Karpathy's autoresearch](https://github.com/karpathy/autoresearch)
to a finite search over small networks. The executable experiment is in
`scripts/train.py`. A run uses a fixed number of minibatches, so the data
budget stays constant on different machines. Record elapsed time separately.

## Choose a model

1. Hold the input boards, proposals, labels, feature extraction, data split
   and validation metric fixed. Never select using the final test partition.
2. On the training split, fit a model that puts one candidate first. Measure
   the mean validation value per board. Count empty openings as zero.
3. Log each trial, its seed, size, time and result. Keep the highest validation
   score and compare simpler variants with the same examples. Retain all
   failures in the trial ledger. Evaluate the geometric ordering as well.
4. Freeze the choice before examining test scores. Refit across initializations
   to measure variation. Run an independent sequential replay on full boards.

## Read the score

For one failed opening, the ranking gets one geometry check. A rejected edit
earns zero. If it passes, compute the larger decrease in target intersection
over union of the two faces, with a floor of zero. Divide by the allowed
decrease of 0.06 and subtract the result from one. The score is the fraction
of tolerances between 0 and 0.06 for which the checked edit would pass.

The score never substitutes for the geometry check. Report acceptance,
target overlap, wall time and complete-board results separately.
