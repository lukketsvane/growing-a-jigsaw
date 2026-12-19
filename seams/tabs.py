"""Optional rounded interlocks, replacing one shared arc at a time."""
from collections import Counter
import math
import numpy as np
import shapely as sh
from .board import coordinates, audit, masks
from .guard import sound, Limits
from .metrics import allocation
from .moves import _BEZ, _left, _unit, _splice, shared_runs, boundary_index, index_update


def _joints(curve, pitch):
    """Offer up to two low-curvature spans with adequate room for shoulders."""
    t = np.r_[0., np.linalg.norm(np.diff(curve, axis=0), axis=1).cumsum()]
    half = np.clip(.20*pitch, 4.65, 8.5)
    if t[-1] < 2.*half:
        return
    options = []
    for c in np.linspace(half, t[-1]-half, 9):
        x = c+np.linspace(-half, half, 11)
        v = np.column_stack([np.interp(x, t, p) for p in curve.T])
        length = np.linalg.norm(v[0]-v[-1])
        if length < 1.86*half:
            continue
        tangent = _unit(v[-1]-v[0])
        ripple = np.max(np.abs((v-v[0])@_left(tangent)))/length
        price = ripple+.08*abs(c/t[-1]-.5)
        options.append((price, c, t, v, half))
    count = 0
    chosen = None
    for offer in sorted(options, key=lambda a:a[0]):
        if chosen is None or abs(chosen-offer[1]) > .64*half:
            yield offer
            chosen = offer[1]
            count += 1
        if count == 2:
            return


def _bulb(offer, curve, sign, variant):
    _, c, t, samples, half = offer
    p, q = samples[[0, -1]]
    mid = (p+q)*.5
    axis = _unit(q-p)
    normal = sign*_left(axis)
    half = np.linalg.norm(q-p)*.5
    neck = max(1.94, (.35+.04*variant)*half)
    r = min(.685*half, neck*(1.46-.11*variant))
    depth = (.59+.1*variant)*half

    def side(x, tangent, s):
        low = mid+s*axis*neck+normal*(.27*depth)
        wide = mid+s*axis*r+normal*depth
        high = mid+normal*(depth+.93*r)
        path = _BEZ@np.stack([x, x+tangent*(half-neck)*.54, low-normal*.30*depth, low])
        part = _BEZ@np.stack([low, low+normal*.23*depth, wide-normal*.37*depth, wide])
        top = _BEZ@np.stack([wide, wide+normal*.53*r, high+s*axis*.55*r, high])
        return np.vstack([path[:-1], part[:-1], top])
    l = side(p, _unit(samples[1]-p), -1.)
    rgt = side(q, _unit(samples[-2]-q), 1.)
    arc = np.vstack([l, rgt[-2::-1]])
    a = max(0, int(np.searchsorted(t, c-offer[-1], side="right"))-1)
    b = min(len(t)-1, int(np.searchsorted(t, c+offer[-1])))
    if np.linalg.norm(curve[a]-p) > 1e-5:
        arc = np.vstack([curve[a], arc])
    if np.linalg.norm(curve[b]-q) > 1e-5:
        arc = np.vstack([arc, curve[b]])
    arc[0] = curve[a]
    arc[-1] = curve[b]
    return a, b, arc


def add_tabs(board, faces=None, anchors=(), seed=0, maximum=3):
    """Tab only if both pieces pass and prior single-donor marks survive."""
    faces = board.faces.copy() if faces is None else faces.copy()
    pitch = math.sqrt(board.domain.area/len(faces))
    vertices = [coordinates(p) for p in faces]
    index = boundary_index(vertices)
    rng = np.random.default_rng(seed)
    options = []
    for i in range(len(faces)):
        if i in anchors:
            continue
        for j, _, _, curve in shared_runs(i, vertices, index):
            if j <= i or j in anchors:
                continue
            offer = next(_joints(curve, pitch), None)
            if offer is not None:
                options.append((offer[0]+rng.uniform(0., .03), i, j, curve))
    degrees = Counter()
    wins, _ = allocation(board, faces)
    windows, area = masks(board)
    protected = [np.flatnonzero(row >= .75) for row in wins.T]
    common = sh.area(sh.intersection(faces, board.targets))
    initial = common/(sh.area(faces)+sh.area(board.targets)-common)
    pairs = set()
    # First give priority to isolated faces, then complete spare connections.
    order = sorted(options, key=lambda r:r[0])
    for priority in (True, False):
        for _, i, j, curve in order:
            if priority and degrees[i] and degrees[j]:
                continue
            if (i, j) in pairs or max(degrees[i], degrees[j]) >= maximum:
                continue
            s = index[(tuple(curve[0]), tuple(curve[1]))][1]
            t = index[(tuple(curve[1]), tuple(curve[0]))][1]
            pair = [i, j]
            sign = rng.choice([-1., 1.])
            for variant, offer in enumerate(_joints(curve, pitch)):
                for side in (sign, -sign):
                    a, b, arc = _bulb(offer, curve, side, variant)
                    u = _splice(vertices[i], s+a, b-a, arc)
                    v = _splice(vertices[j], t-b+1, b-a, arc[::-1])
                    obj = np.array([sh.Polygon(u), sh.Polygon(v)], object)
                    if not (sh.is_valid(obj).all() and sh.is_ccw(sh.get_exterior_ring(obj)).all()):
                        continue
                    target = board.targets[pair]
                    common = sh.area(sh.intersection(obj, target))
                    iou = common/(sh.area(obj)+sh.area(target)-common)
                    if (iou < initial[pair]-.085).any():
                        continue
                    if any((sh.area(sh.intersection(piece, windows[protected[k]])) <
                            .75*area[protected[k]]).any() for k, piece in zip(pair, obj)):
                        continue
                    if not sound(obj, Limits()):
                        continue
                    index_update(index, vertices, i, u)
                    index_update(index, vertices, j, v)
                    faces[pair] = obj
                    degrees[i] += 1
                    degrees[j] += 1
                    pairs.add((i, j))
                    break
                if (i, j) in pairs:
                    break
    audit(faces, board.domain)
    return faces, {"tabs":len(pairs), "tabbed_pieces":len(degrees)}
