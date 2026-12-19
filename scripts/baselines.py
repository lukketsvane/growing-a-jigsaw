"""Shape-aware baselines using the same poses, surface channels and contour tracer."""
from seams.competition import contest, project, draw
from seams.field import Atlas
from seams.bridges import bridges


def baseline(layout, name, panel=None, **project_args):
    if panel is None:
        panel = Atlas(layout)
    if name.startswith("path/"):
        from seams.corridors import corridors
        parameters = list(map(float, name.split("/")[1:]))
        values = corridors(layout, panel, *parameters)
        return project(layout, *contest(layout, panel, values), **project_args)
    if name.startswith(("bridge/", "claim/")):
        values = bridges(layout, panel, float(name.split("/")[1]), name.startswith("bridge"))
        return project(layout, *contest(layout, panel, values), **project_args)
    return draw(layout, name, panel=panel, **project_args)
