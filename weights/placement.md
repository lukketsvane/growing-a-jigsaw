# Learning where to put a drawing

A narrow inlet faces the edge of the board. Even a good allocation rule
may be unable to reach it. We ask the model to predict that failure while
there is still time to turn the drawing.

These two experimental checkpoints go together. They use Apache 2.0.

| File | Role | SHA-256 |
| --- | --- | --- |
| `both-easy-1441.npz` | Fixed allocation model used to generate responses | `c743aa67fddcceeeb1c001d7050c6395bca388af617ee3b65ad6f7aeb82a9e44` |
| `site-2x64-1441.npz` | Placement model with two hidden layers of 64 units | `99af6eb8731c51fe8c91d70f57d16d0f6d680c8e601e14cd0b91fb187f1b8726` |

## Run the comparison

From the repository root after installing the package, run

```sh
python -m scripts.place_bench --weights weights/both-easy-1441.npz --values weights --poses default matching clear learned=value/2x64/.2/.5/0/0 --out work/placement.jsonl
```

All four runs receive the same lists of source drawings. The first uses
the original random initial poses. The next two price the distance to the
rim before matching drawings to sites. The third also penalises mouths
near the rim during packing. The fourth scores 32 angles per site for a
freely rotatable drawing, selects the best angle and solves a linear
assignment. The continuous contact optimiser then refines the poses.
The model sees the unlabelled neighbouring sites. It cannot anticipate
every interaction between two eventual neighbours.

The outcome of interest is the number of gaps that pass the area,
retention and width tests after an SVG round trip. Divide `robust` by
`gaps` for each board with a mark. A failed board earns zero.
The ranking on the 48 development boards is exploratory.

## Refit

Use the PyTorch environment described in the [training instructions](../README.md).
First make the training and validation packs and the standard tensors. To
retrain the allocation model from scratch, run

```sh
python -m scripts.plan --corridor
python -m scripts.train_routes --out work/new --trials both-easy --seeds 1441 --steps 1800 --batch 16 --graph
```

To collect the placement targets with the distributed allocator and
refit the placement model, run

```sh
python -m scripts.observe --checkpoint weights/both-easy-1441.npz --count 2048
python -m scripts.placement --make --device cpu --nets 2x64 --steps 2000 --out work/placement
```

The observation set uses a separate seed range and the training shapes
only. We fit on 1,792 layouts and compute prediction loss on the remaining
256. Unlike the allocation model, the placement model uses measured
outcomes of earlier decisions. This is supervised prediction under the
observation policy. It provides no guarantee about the result of an
individual alternative action. Exact checkpoint bytes can vary across
platforms. The SHA-256 values identify the files used here.
