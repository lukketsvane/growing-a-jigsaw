"""Rigid motions for illustrating the exported puzzles."""

import math

import numpy as np


def pose(pts, origin, shift, theta):
    a = math.radians(theta)
    cs, sn = np.cos(a), np.sin(a)
    m = np.array([[cs, sn], [-sn, cs]])
    return (pts - origin) @ m + origin + shift


def layout(shot, v, ids, g, centers, pins):
    mask = np.ones(len(v), bool)
    moves = {}
    angle, azi = 21, 3
    target = (282, -275, 2)
    span = 720
    focus = 0
    if shot == "opened":
        use = g[ids] == 1
        v[use, :2] = pose(v[use, :2], [205, -352], [-111, 239], 2)
        moves = {
            291: (-56, -300, 16),
            293: (-85, -393, -23),
            294: (-15, -522, -14),
            299: (528, -370, -9),
            300: (526, -449, 17),
            298: (514, -301, 22),
            309: (-32, -42, 7),
            311: (54, -40, -18),
            313: (114, -44, 17),
        }
        target = (226, -288, 0)
        span = 799
        angle = 23
        azi = 4
    elif shot == "deck":
        mask = g[ids] == 1
        moves = {
            309: (76, -257, 19),
            310: (151, -243, -14),
            311: (230, -231, -1),
            312: (260, -472, 12),
            313: (305, -440, -13),
        }
        target = (206, -350, 0)
        span = 460
        angle = 33
        azi = -11
    elif shot == "macro":
        moves = {310: (-100, -100, 0), 311: (-110, -170, 0)}
        target = (201, -380, 3)
        span = 161
        angle = 52
        azi = -18
        focus = 1
    elif shot == "trail":
        moves = {292: (129, -181, -15), 293: (207, -176, 16), 294: (279, -185, 2)}
        target = (183, -237, 3)
        span = 310
        angle = 43
        azi = 10
        focus = 1
    elif shot == "detail":
        target = (132, -317, 3)
        span = 215
        angle = 58
        azi = 24
        focus = 1
    elif shot == "full":
        angle = 8
        azi = 0
        span = 645
    elif shot == "hull":
        mask = g[ids] == 1
        target = (204, -353, 2)
        span = 412
        angle = 21
        azi = 0
    for i, (x, y, theta) in moves.items():
        use = ids == i
        origin = v[use, :2].mean(0)
        v[use, :2] = pose(v[use, :2], origin, np.asarray([x, y]) - origin, theta)
    return mask, angle, azi, target, span, focus
