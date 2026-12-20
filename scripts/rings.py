"""When the seven-section loop grows, how many sections have to move?

Run python -m scripts.rings. A route is an undirected cycle on fixed sites.
A turn changes which sides of a section carry the ends of its line.
"""

from collections import Counter
from itertools import product

from scripts.ways import PORTS, layout
from seams.itinerary import Plan, kind, rotation_cost, trace
from seams.modules import MOVES

# In the printed solution these are the positions of sections 0 to 18.
# The seven blue figures are first. Their centres match the small board.
INNER = ((-1, 1), (0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (0, 0))
OUTER = (
    (2, -1),
    (-2, 2),
    (-2, 0),
    (0, 2),
    (-1, 2),
    (-1, -1),
    (-2, 1),
    (2, 0),
    (1, -2),
    (0, -2),
    (2, -2),
    (1, 1),
)
CENTRE = 6
NORTH = 16
START = INNER + OUTER
# Section order along the larger circuit, expressed as sites, not tile IDs.
CIRCUIT = (
    (-1, -1),
    (-1, 0),
    (0, -1),
    (0, -2),
    (1, -2),
    (2, -2),
    (2, -1),
    (1, -1),
    (0, 0),
    (-1, 1),
    (0, 1),
    (1, 0),
    (2, 0),
    (1, 1),
    (0, 2),
    (-1, 2),
    (-2, 2),
    (-2, 1),
    (-2, 0),
)


def directions(path):
    """The two sides used at each site of a closed walk."""
    ends = {}
    for i, (x, y) in enumerate(path):
        a, b = path[i - 1], path[(i + 1) % len(path)]
        ends[x, y] = tuple(sorted(MOVES.index((u - x, v - y)) for u, v in (a, b)))
    return ends


def inventory(pairs):
    counts = Counter(kind(*pair) for pair in pairs)
    return tuple(counts[i] for i in (1, 2, 3))


def walks(sites):
    """All cycles up to traversal direction, before checking the inventory."""
    start = sites[0]
    graph = {
        (x, y): [(x + i, y + j) for i, j in MOVES if (x + i, y + j) in sites] for x, y in sites
    }

    def extend(path, rest):
        if not rest:
            if path[1] < path[-1] and start in graph[path[-1]]:
                yield directions(path)
            return
        for site in graph[path[-1]]:
            if site in rest:
                yield from extend(path + [site], rest - {site})

    yield from extend([start], set(sites) - {start})


def solution():
    """Swap the centre with the northern tip. The old ring stays in place."""
    cells = list(START)
    cells[CENTRE], cells[NORTH] = cells[NORTH], cells[CENTRE]
    wanted = directions(CIRCUIT)
    turns = [rotation_cost(p, wanted[c]) for p, c in zip(PORTS, cells, strict=True)]
    plan = Plan(cells, turns, [cells.index(c) for c in CIRCUIT], True)
    trace(PORTS, plan)
    return plan


def first_sheet():
    """Put the seven blue figures in their small loop with the animal turned."""
    turns = solution().turns.copy()
    turns[:7] = [0, 0, 0, 0, 0, 0, 1]
    return Plan(list(START), turns, [], False)


def audit():
    small = list(walks(INNER))
    possible = list(walks(START))
    large = [p for p in possible if inventory(p.values()) == inventory(PORTS)]
    inside = Counter(inventory(p[t] for t in INNER) for p in large)

    def same(a, b):
        return sum(a[t] == b[t] for t in INNER)

    # Count whether each of the original seven sites could retain both ends.
    fixed = Counter(same(a, b) for a, b in product(small, large))
    all_outside = Counter(
        inventory(p.values()) for p in possible if sum(kind(*p[t]) == 3 for t in OUTER) == 5
    )
    plan = solution()
    before = dict(zip(INNER, PORTS[:7], strict=True))
    after = directions(CIRCUIT)
    assert layout("rose").turns == [0] * 7
    assert before in small and after in large
    assert sum(c in INNER for c in plan.cells[:7]) == 6
    assert same(before, after) == max(fixed)
    return {
        "seven_routes": len(small),
        "nineteen_unrestricted": len(possible),
        "nineteen_matching": len(large),
        "inner_bends": dict(inside),
        "unchanged_sites": dict(sorted(fixed.items())),
        "five_straights_on_rim": dict(all_outside),
    }


if __name__ == "__main__":
    for key, value in audit().items():
        print(key, value)
    print("Turns from small solution in clockwise sixths", solution().turns[:7])
    print("Turns for the arriving section", solution().turns[NORTH])
