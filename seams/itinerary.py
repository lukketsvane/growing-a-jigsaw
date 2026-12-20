"""A line entering and leaving each sector once. No artwork changes with the layout."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .modules import MOVES, location, rotation


@dataclass(frozen=True)
class Plan:
    cells: list
    turns: list
    order: list
    closed: bool


def rotation_cost(ports, required):
    for k in (0, 1, -1, 2, -2, 3):
        if {(p + k) % 6 for p in ports} == set(required):
            return k
    return None


def follow(ports, directions, origin=(0, 0), enter=None, order=None):
    """Match physical sectors to a requested path with minimum total rotation."""
    n = len(ports)
    d = list(map(int, directions))
    if n != len(d) or any(t not in range(6) for t in d):
        raise ValueError("One exit direction per sector")
    x, y = origin
    cells = []
    pairs = []
    for j, k in enumerate(d):
        incoming = d[j - 1] if j or enter is None else enter
        pairs.append(((incoming + 3) % 6, k))
        cells.append((x, y))
        dx, dy = MOVES[k]
        x += dx
        y += dy
    if len(set(cells)) != n:
        raise ValueError("The route visits a sector twice")
    if enter is None and (x, y) != cells[0]:
        raise ValueError("The path must close")
    if enter is not None:
        a, b = MOVES[(enter + 3) % 6]
        if (x, y) in cells or (origin[0] + a, origin[1] + b) in cells:
            raise ValueError("An open end faces a sector")
    turns = [[rotation_cost(p, r) for p in ports] for r in pairs]
    if order is None:
        cost = np.array([[abs(k) if k is not None else np.inf for k in row] for row in turns])
        # Prefer to keep the printed order in ties.
        cost += (np.arange(n)[:, None] - np.arange(n)[None, :]) ** 2 / (n**3 + 1)
        order = linear_sum_assignment(cost)[1].tolist()
    if sorted(order) != list(range(n)):
        raise ValueError("Check the sector order")
    xy = [None] * n
    rotations = [0] * n
    for j, i in enumerate(order):
        if turns[j][i] is None:
            raise ValueError("This bend is missing")
        xy[i], rotations[i] = cells[j], turns[j][i]
    return Plan(xy, rotations, order, enter is None)


def trace(ports, plan):
    """Recover the ink graph independently, using only sector positions and rotations."""
    site = {xy: i for i, xy in enumerate(plan.cells)}
    graph = [set() for _ in ports]
    exposed = []
    for i, ((x, y), t) in enumerate(zip(plan.cells, plan.turns)):
        for p in ports[i]:
            a, b = MOVES[(p + t) % 6]
            j = site.get((x + a, y + b))
            if j is None:
                exposed.append((i, p))
                continue
            if (p + t + 3 - plan.turns[j]) % 6 not in ports[j]:
                raise ValueError("Mismatched artwork")
            graph[i].add(j)
    seen = set()
    todo = [0]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(graph[i])
    if len(seen) != len(ports):
        raise ValueError("The ink forms separate paths")
    if len(exposed) != (0 if plan.closed else 2):
        raise ValueError("Wrong number of ends")
    return graph, exposed


def point(port, r):
    return location(*MOVES[port], r) / 2


def seam_error(arcs, plan, r):
    """Distance between adjoining ink centre lines and angle error in degrees."""
    ends = []
    for i, j in enumerate(plan.order):
        a, b = plan.order[(i + 1) % len(plan.order)], j
        if not plan.closed and i == len(plan.order) - 1:
            break
        row = []
        for k in (a, b):
            p = np.asarray(arcs[k]) @ rotation(plan.turns[k]) + location(*plan.cells[k], r)
            row.append([(p[0], p[1] - p[0]), (p[-1], p[-2] - p[-1])])

        def mismatch(u, v):
            x, h = u
            y, k = v
            return float(np.linalg.norm(x - y)), float(
                np.degrees(
                    np.arccos(np.clip(-h @ k / (np.linalg.norm(h) * np.linalg.norm(k)), -1.0, 1.0))
                )
            )

        ends.append(min(mismatch(u, v) for u in row[0] for v in row[1]))
    return np.max(ends, axis=0).tolist()


def kind(a, b):
    if a == b:
        raise ValueError("A path must leave on a different side")
    return min((a - b) % 6, (b - a) % 6)


def cycles(cells, ports):
    """Undirected Hamiltonian cycles with the available multiset of port pairs.

    Fix the first site. On return keep one of the two traversal directions.
    Rows are in traversal order. Cells themselves are in a fixed frame.
    """
    from collections import Counter

    n = len(ports)
    if n != len(cells) or len(set(cells)) != n or n < 3:
        raise ValueError("Check cells")
    index = {c: i for i, c in enumerate(cells)}
    edges = [
        {index[x + a, y + b]: d for d, (a, b) in enumerate(MOVES) if (x + a, y + b) in index}
        for x, y in cells
    ]
    budget = Counter(kind(a, b) for a, b in ports)

    def visit(path, left):
        v = path[-1]
        if not left:
            if 0 not in edges[v] or path[1] > v:
                return
            final = kind(edges[v][path[-2]], edges[v][0])
            first = kind(edges[0][v], edges[0][path[1]])
            if budget == Counter((final, first)):
                yield tuple(path)
            return
        allowed = left | {0, v}
        if not any(j in left for j in edges[0]):
            return
        if any(len(allowed.intersection(edges[k])) < 2 for k in left):
            return
        for w in edges[v]:
            if w not in left:
                continue
            if len(path) == 1:
                yield from visit(path + [w], left - {w})
            else:
                k = kind(edges[v][path[-2]], edges[v][w])
                if budget[k]:
                    budget[k] -= 1
                    yield from visit(path + [w], left - {w})
                    budget[k] += 1

    yield from visit([0], set(range(1, n)))


def arrangements(ports, cycle_count):
    """Fixed-frame assignments of labelled sectors, with a choice of two turns on straights."""
    from math import factorial

    bends = [kind(a, b) for a, b in ports]
    ways = cycle_count
    for k in (1, 2, 3):
        ways *= factorial(bends.count(k))
    return ways * 2 ** bends.count(3)


def sample(cells, ports, rng):
    """A uniform draw from all fixed-frame solutions with a single closed path."""
    solutions = list(cycles(cells, ports))
    if not solutions:
        raise ValueError("No compatible cycle")
    chosen = solutions[rng.integers(len(solutions))]
    shape = [cells[i] for i in chosen]
    buckets = {k: [i for i, p in enumerate(ports) if kind(*p) == k] for k in (1, 2, 3)}
    for bucket in buckets.values():
        rng.shuffle(bucket)
    n = len(cells)
    turns = [0] * n
    assigned = [None] * n
    order = []
    for j, (x, y) in enumerate(shape):
        req = [MOVES.index((a - x, b - y)) for a, b in (shape[j - 1], shape[(j + 1) % n])]
        k = kind(*req)
        i = buckets[k].pop()
        a = rotation_cost(ports[i], req)
        if k == 3:
            a += int(rng.integers(2)) * 3
        turns[i] = a % 6
        assigned[i] = (x, y)
        order.append(i)
    p = Plan(assigned, turns, order, True)
    trace(ports, p)
    return p
