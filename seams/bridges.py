"""Offer the stroke to a nearby piece and let the network revise the bid."""
import cv2
import numpy as np
import shapely as sh
from .field import CLIP


def bridges(layout, panel, size=1., extend=True):
    """Offer each protected stroke to a nearby core with a short connection.

    Select among the four closest cores. A donor pays for the length of the
    bridge, misalignment at the outer end, and crossing any other target.
    Rival offers compete by their signed distance to the proposed stroke.
    """
    if len(layout.targets) == 1:
        return [v.distance*CLIP for v in panel.views]
    pitch = panel.pitch
    pitch_px = panel.samples/pitch
    cores = sh.buffer(layout.targets, -min(1.7, .07*pitch), quad_segs=5)
    empty = sh.is_empty(cores)
    cores[empty] = layout.targets[empty]
    offers = [v.distance*CLIP for v in panel.views]
    tree = sh.STRtree(layout.targets)
    for o in layout.openings:
        start, end = o.path[[0, -1]]
        towards = (end-start)/np.linalg.norm(end-start)
        origin = sh.Point(end)
        distance = sh.distance(origin, cores)
        distance[o.owner] = np.inf
        shortlist = np.argsort(distance, kind="stable")[:min(4, len(cores)-1)]
        if distance[shortlist[0]] > .85*pitch:
            continue
        choice = None
        for j in shortlist:
            connect = sh.shortest_line(origin, cores[j])
            xy = sh.get_coordinates(connect)[-1]
            price = distance[j]+.5*max(0., (end-xy)@towards)
            if price > .92*pitch:
                continue
            other = tree.query(connect)
            other = other[other != j]
            if len(other):
                price += 2.*sh.length(sh.intersection(layout.targets[other], connect)).sum()
            if choice is None or price < choice[0]:
                choice = price, j, xy
        if choice is None:
            continue
        _, j, xy = choice
        a, b = panel.views[j].rect
        pts = np.vstack([o.path, xy]) if extend else o.path
        v = np.rint((pts/panel.step-[b.start+.5, a.start+.5])*8.).astype(np.int32)
        free = np.ones(offers[j].shape, np.uint8)
        cv2.polylines(free, [v], False, 0, 1, shift=3)
        gap = cv2.distanceTransform(free, cv2.DIST_L2, 5)/pitch_px
        radius = size*max(2.04, o.radius)
        offers[j] = np.maximum(offers[j], (radius-gap)/pitch)
    return offers



def plan(layout, panel, proposal=1):
    if proposal == 2:
        from .corridors import corridors
        offers = corridors(layout, panel, size=1.14, avoid=1., launch=.035)
    else:
        offers = bridges(layout, panel)
    first = np.full(panel.shape, -1., np.float32)
    second = first.copy()
    who = np.full(panel.shape, -1, np.int32)
    for i, (view, d) in enumerate(zip(panel.views, offers)):
        k = view.rect
        second[k] = np.maximum(second[k], np.minimum(first[k], d))
        who[k][d > first[k]] = i
        first[k] = np.maximum(first[k], d)
    for i, (view, d) in enumerate(zip(panel.views, offers)):
        k = view.rect
        other = np.where(who[k] == i, second[k], first[k])
        a = np.stack([d, other])
        yield np.rint(np.clip(a/CLIP, -1., 1.)*127.).astype(np.int8)
