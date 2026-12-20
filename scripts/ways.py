"""Part numbers refer to the same 19 sets of pieces in every view."""

from seams.itinerary import follow, trace

PORTS = [
    tuple(map(int, s)) for s in "05 35 24 13 02 05 23 34 04 15 04 03 01 14 23 03 25 13 03".split()
]
PATHS = {
    "rose": ("0543202", None, list(range(7))),
    "tide": ("0105404", 2, list(range(7))),
    "field": (
        "0104533500120223344",
        None,
        [12, 3, 10, 7, 9, 6, 11, 0, 4, 18, 17, 2, 5, 14, 16, 1, 15, 8, 13],
    ),
    "wing": ("0051055122124424334", None, None),
    "ship": ("1000154055423132333", None, None),
    "eye": ("0011213331344043505", None, None),
    "twins": ("0205112213454224455", None, None),
}


def layout(which):
    d, start, order = PATHS[which]
    ports = PORTS[: len(d)]
    plan = follow(ports, d, enter=start, order=order)
    trace(ports, plan)
    return plan
