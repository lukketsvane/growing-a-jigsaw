"""Regenerate all nine study figures from the released weights and data."""

import tempfile
from pathlib import Path

import cv2
from threadpoolctl import threadpool_limits

from paper.actions import view
from paper.boats import picture
from paper.handover import make
from paper.ink import PROJECT
from paper.machine import system
from paper.paired import draw
from paper.retention import chart
from scripts.synthetic import one, setup
from seams.predict import Field


def first_six():
    weights = PROJECT / "weights" / "study"
    path = weights / "arm-clean-1441.npz"
    point = weights / "arm-point-1441.npz"
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        m = Field(path)
        picture(m)
        with tempfile.TemporaryDirectory() as d:
            layout = Path(d) / "820015.npz"
            setup("valid")
            one((layout, 820015, 3, 88))
            make(layout, [point, path], 10, "handover", 41)
        system()
        view(m, weights, weights, [26, 10, 37], 37, "positions")
        draw()
        chart(
            PROJECT / "results" / "study" / "windows.csv", "pixel", "path", "retention"
        )


if __name__ == "__main__":
    from paper import radius, transfer

    first_six()
    transfer.width_example()
    transfer.specimen()
    radius.draw()
