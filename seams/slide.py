"""An independent straight-translation test on exported geometry.

Assume a positive uniform kerf, rigid pieces, no frame and no rotation.
A contact ends a move. A free group is a nonempty proper subset of pieces
whose members all move by the same vector while the rest stay still.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
import shapely as sh

TAU = math.tau
TOL = 1.e-10


def outlines(faces, kerf, step=.75):
    post = sh.buffer(faces, -kerf/2, quad_segs=12)
    if np.any(sh.is_empty(post) | (sh.get_type_id(post) != 3) |
              (sh.get_num_interior_rings(post) > 0)):
        raise ValueError("Kerf erased or separated a piece")
    parts = []
    for shape in sh.segmentize(post, step):
        points = sh.get_coordinates(shape.exterior)[:-1]
        edges = np.roll(points, -1, axis=0) - points
        keep = (edges**2).sum(1) > 1.e-18
        p, e = points[keep], edges[keep]
        parts.append((p, e, cKDTree(p), cKDTree(p+.5*e)))
    return post, parts


def contacts(a, b, travel, step=.75):
    """Segments in relative displacement space. First contact is vertex-edge."""
    rows = []
    for (p, _, vertices, _), (q, e, _, centres), sign in ((a, b, 1.), (b, a, -1.)):
        hits = vertices.sparse_distance_matrix(centres, travel+.5*step+TOL,
                                               output_type="coo_matrix")
        rows.append(sign*np.column_stack([q[hits.col]-p[hits.row], e[hits.col]]))
    return np.concatenate(rows)


def intervals(segments, travel):
    """Intersect contact segments with a disc and merge their angular ranges."""
    p, e = segments[:, :2], segments[:, 2:]
    scale = np.einsum("ij,ij->i", e, e)
    t = -(p*e).sum(1)/scale
    delta = (travel**2 - ((p+t[:, None]*e)**2).sum(1))/scale
    half = np.sqrt(np.maximum(delta, 0.))
    lo, hi = np.maximum(0., t-half), np.minimum(1., t+half)
    ok = hi > lo+1.e-13
    if not ok.any():
        return np.zeros((0, 2))
    def angle(s):
        q = p[ok]+s[ok, None]*e[ok]
        return np.arctan2(q[:, 1], q[:, 0]) % TAU

    a, b = angle(lo), angle(hi)
    small, large = np.minimum(a, b), np.maximum(a, b)
    wrap = large-small > math.pi
    start = np.r_[small[~wrap], large[wrap], np.zeros(wrap.sum())]
    stop = np.r_[large[~wrap], np.full(wrap.sum(), TAU), small[wrap]]
    order = start.argsort()
    start, stop = start[order], np.maximum.accumulate(stop[order])
    first = np.flatnonzero(np.r_[True, start[1:] > stop[:-1]+TOL])
    last = np.r_[first[1:]-1, len(stop)-1]
    return np.column_stack([start[first], stop[last]])


def _reachable(n, source, dest):
    """Reachable set from piece 0, as an integer bit set."""
    links = [0]*n
    for a, b in zip(source, dest):
        links[a] |= 1 << b
    future = seen = 1
    while future:
        one = future & -future
        add = links[one.bit_length()-1] & ~seen
        future = (future ^ one) | add
        seen |= add
    return seen


def free_group(n, source, dest):
    """Strong iff no proper outgoing-closed set exists. Return one witness."""
    all_bits = (1 << n)-1
    group = _reachable(n, source, dest)
    if group == all_bits:
        group ^= _reachable(n, dest, source)
    return [i for i in range(n) if (group >> i) & 1] if group else []


def angular(n, pairs, ranges):
    """Test every open event interval. Contact at an endpoint only adds edges."""
    totals = np.array([np.sum(a[:, 1]-a[:, 0]) for a in ranges])
    stops = totals > TAU-TOL
    participants = np.unique(pairs[stops])
    result = dict(blocked=int(stops.sum()), participants=int(len(participants)),
                  all_groups=True, open_degrees=0., free_example=None, intervals=0)
    # Opposite directions transpose the graph, preserving strong connectivity.
    events = np.concatenate([np.array([0., math.pi]),
                             *(a.ravel() % math.pi for a in ranges)])
    cuts = np.unique(events)
    lengths = np.diff(cuts)
    mid = .5*(cuts[:-1]+cuts[1:])
    mid, lengths = mid[lengths > TOL], lengths[lengths > TOL]
    result["intervals"] = 2*len(mid)
    both = np.concatenate((pairs[stops], pairs[stops, ::-1]))
    a, b = both.T.tolist()
    if not free_group(n, a, b):
        return result
    directed = np.concatenate([pairs, pairs[:, ::-1]])
    x = np.r_[mid, mid+math.pi]
    meet = np.zeros((len(pairs), x.size), dtype=bool)
    for i, segments in enumerate(ranges):
        for lo, hi in segments:
            meet[i] |= (lo <= x) & (x <= hi)
    edges = np.vstack(np.hsplit(meet, 2)).T
    longest = 0.
    for angle, length, active in zip(mid, lengths, edges):
        source, dest = directed[active].T.tolist()
        example = free_group(n, source, dest)
        if example:
            result["all_groups"] = False
            result["open_degrees"] += math.degrees(2*length)
            if length > longest:
                longest = length
                result["free_example"] = dict(degrees=math.degrees(angle), pieces=example)
    return result


def assess(faces, kerf=.25, travel=(.5, 1.), step=.75):
    """Include all close pairs, even if they had no common cut before kerf."""
    if len(faces) < 2:
        raise ValueError("A movement test needs at least two pieces")
    if min(kerf, step, *travel) <= 0 or not travel:
        raise ValueError("Kerf, step and all travel distances must be positive")
    limit = max(travel)
    post, parts = outlines(faces, kerf, step)
    i, j = sh.STRtree(post).query(post, predicate="dwithin", distance=limit+TOL)
    pairs = np.column_stack([i[i < j], j[i < j]])
    grid = {d: [] for d in travel}
    for a, b in pairs:
        rows = contacts(parts[a], parts[b], limit, step)
        for d in grid:
            grid[d].append(intervals(rows, d))
    return {d: angular(len(faces), pairs, ranges) for d, ranges in grid.items()}
