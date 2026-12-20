"""Shape-aware baselines using the same poses, surface channels and contour tracer."""
import numpy as np
from seams.competition import contest, project, draw
from seams.field import Atlas
from seams.bridges import bridges


def baseline(layout, name, panel=None, **project_args):
    if panel is None:
        panel = Atlas(layout)
    if name.startswith(("protect/", "protect-line/")):
        # A stronger analytical comparison. Increase the bidding strength
        # inside each drawing without changing the offered donor or its route.
        from seams.corridors import corridors
        from seams.field import CLIP
        size, amount, inset, radius = map(float, name.split("/")[1:])
        if name.startswith("protect-line/"):
            values = bridges(layout, panel, size)
        else:
            values = corridors(layout, panel, size=size, avoid=1., launch=.035)
        def adjust(k, field):
            depth = CLIP*panel.views[k].distance
            guard = np.clip(.5+(depth-inset)/radius, 0., 1.)
            return field + amount*guard
        return project(layout, *contest(layout, panel, (adjust(k, v) for k, v in enumerate(values))),
                       **project_args)
    if name.startswith("path/"):
        from seams.corridors import corridors
        parameters = list(map(float, name.split("/")[1:]))
        values = corridors(layout, panel, *parameters)
        return project(layout, *contest(layout, panel, values), **project_args)
    if name.startswith(("bridge/", "claim/")):
        values = bridges(layout, panel, float(name.split("/")[1]), name.startswith("bridge"))
        return project(layout, *contest(layout, panel, values), **project_args)
    return draw(layout, name, panel=panel, **project_args)
