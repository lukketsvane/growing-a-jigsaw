# Farlei

[Turn a section, find a new loop or follow the line](https://lukketsvane.github.io/growing-a-jigsaw/#farlei)

![Farlei. A vermilion line passes between nineteen figures.](../../docs/assets/farlei-still.webp)

The red line passes through every section once. At the edge of a section it leaves the wood at a right angle. Any of the six sides of a neighbouring section will fit there. Only some carry the line on. Turn the section with the ship, for instance. You can break the drawing without opening the joint.

## Choose a set

| Set | Pieces | Width × height in mm | Line length | Files |
|---|---:|---:|---:|---|
| Seven sections | 100 | 291.54 × 318.18 | 8.62 m | [Cut](cut-100.svg) · [Print](print-100.svg) |
| Twelve extra sections | 214 | 372.54 × 364.95 | 15.60 m | [Cut](cut-214.svg) · [Print](print-214.svg) |
| All nineteen together | 314 | 453.54 × 505.24 | 23.26 m | [Cut](cut-314.svg) · [Print](print-314.svg) |

Choose either the 314-piece file or the combination of 100 and 214. Cutting all three duplicates the entire set. The rectangular extension layout packs the remaining sections for production. The line closes when all nineteen sections are assembled in the Field arrangement.

The cut drawings contain shared blue paths and one red exterior. Each print drawing carries the corresponding colour art in the same frame and at the same scale. The decorative linework belongs to the print alone. Keep the two files separate. Use the original dimensions and test the fit and registration first. There are no power, speed or machine settings here. Confirm the material, settings and clearances with the workshop operator. No physical trial has taken place.

## How many solutions?

Label each group by its own small pieces. On the compact board, a solution visits all 19 sites once and comes back to the start, using a distinct edge to enter and leave each site. The pairs of edges on the 19 physical sections are separated by one side step on six sections, two on eight, and three on five.

Fix a start site and enumerate paths through unused adjacent sites. Reject paths that use too many bends of a kind, leave a site with too few available neighbours, or cannot return to the start. At closure check the two last bends and keep one orientation per circuit. This leaves **72 undirected circuits** in fixed coordinates. For each one, the distinct sections within each class may be permuted. Only the five straight sections have a second turn that preserves the same pair of ports.

```text
72 × 6! × 8! × 5! × 2⁵ = 8,026,324,992,000
```

Since all sections are labelled, no nonidentity rotation of the board fixes an assignment. Counting whole-board rotations once gives **1,337,720,832,000 placements** on this outline alone. A reflection would require flipping the printed face. This count distinguishes permutations of physical sections. The number of ways to trace the line through the fixed sites remains 72. In the small hexagon the corresponding count is 6 × 3! × 4! ÷ 6 = 144.

## Can the seven stay together?

[Print the two puzzles on A4](https://lukketsvane.github.io/growing-a-jigsaw/puzzles.pdf) or [at a larger size on A3](https://lukketsvane.github.io/growing-a-jigsaw/puzzles-a3.pdf). Print one side at a time at 100%. The 40 mm bar checks the scale. On A3 the five people are the size of the original cut. On the second sheet each hexagon stands for a complete section of Farlei. The straight edges are for scissors. The figures, line and pair of exits come from the original artwork.

Turn the centre one step to the left. The line closes through the seven blue figures. Surround them with the twelve black ones. Can the blue figures all stay inside when a single loop visits all nineteen?

<details>
<summary>The answer and the count</summary>

[See both solutions on one sheet.](https://lukketsvane.github.io/growing-a-jigsaw/answers.pdf)

At least one blue figure has to leave. Of the 1,284 undirected circuits on nineteen fixed sites, 72 use the available six tight bends, eight wide bends and five straights. Each of these 72 needs exactly one straight in the inner seven. The original seven have none. A straight here means that the line meets opposite sides, even if it curves on the way.

There are six small circuits. For each of the 432 pairs of small and large routes, count the inner sites where the line uses the same two sides. There are 144 pairs with no match, 168 with one and 120 with two. The solution on the answer sheet keeps two sections still, turns four in place and exchanges the centre with the top. The other eleven stay put.

From the repository root, `python -m scripts.rings` enumerates the unfiltered routes, checks the bend counts and traces the solution. To draw the sheets again, install the paper dependencies with `python -m pip install ".[paper]"` and run `python -m paper.reader`. [The first puzzle](../innsegling) uses the five people from the ship.

</details>

## What was measured?

The neural field grew the smaller pieces around one fitted figure per section. The edge template, the 19 example choices, the curves of the ink, the path search and geometric joint repairs are separate design decisions. This is a worked application outside the evaluation set.

Each of the [19 groups](sections.json) and seven example assemblies was checked at simulated kerfs of 0.20, 0.25 and 0.30 mm. For each we tested connected width and all angles of common straight travel for every proper nonempty subset at 0.5 and 1 mm. A graph of directed contacts lets us check subsets without listing them. The 214-piece rectangle serves as a cutting layout. The tests omit rotations, friction, tilt, wood variation and registration error. We checked the following examples individually. The combinatorial count above comes from the compatibility rules, without physical simulation of every placement.

| Pieces | Shape | Windows in the board | Topology of the line |
|---:|---|---:|---|
| 100 | [Ring](rose.json) | 0 | Loop |
| 100 | [Wave](tide.json) | 0 | Open |
| 314 | [Field](field.json) | 0 | Loop |
| 314 | [Wing](wing.json) | 0 | Loop |
| 314 | [Ship](ship.json) | 0 | Loop |
| 314 | [Eye](eye.json) | 1 | Loop |
| 314 | [Twins](twins.json) | 2 | Loop |

The same 100 faces appear in both editions. We checked every transformed face against its counterpart after reading the rounded SVG back into polygons. The largest measured Hausdorff discrepancy across displayed arrangements was below 0.000002 mm. This concerns coordinates alone. The field, the ship and the windows have different exposed boundaries, so their total visible seam lengths differ. All 314 faces come from one cut inventory.

## Reproduce the edition

Run in a checkout with the dependencies in `pyproject.toml`. The first step replays the chosen seeds and takes several minutes on a CPU. Numerical differences between platforms can change the sequence of accepted edits. The archived paths and their digests define this edition.

```sh
python -m scripts.rosette work/sections --edition
python -m scripts.rearrange work/sections work/farlei --sections
python -m scripts.farlei work/sections work/plates --plans field eye twins ship wing rose tide --themes night sun --png 1800
python -m scripts.atlas work/sections work/site
```

For a smaller run add `--sectors 7` to the first command and `--plans rose tide` to the second. The first seven seeds recover the 100-piece version. To explore other solutions use `seams.itinerary.sample` with `scripts.ways.PORTS` and a compatible layout.

Artwork and diagrams by Iver Finne under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Drawing credits and adaptations](CREDITS.txt). Original code and released example weights under Apache 2.0.
