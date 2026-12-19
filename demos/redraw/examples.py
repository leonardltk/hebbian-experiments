"""Fresh original pen gestures in mm. Used only to create the test clips."""

import numpy as np


def curve(p, *arcs):
    path = [np.asarray(p, float)]
    for b, c, d in arcs:
        a = path[-1]
        for t in np.arange(1, 41) / 40:
            u = 1 - t
            path.append(
                u**3 * a
                + 3 * u * u * t * np.asarray(b)
                + 3 * u * t * t * np.asarray(c)
                + t**3 * np.asarray(d)
            )
    return np.array(path)


def ring(x, y, r):
    t = np.linspace(0, 2 * np.pi, 61)
    return np.stack([x + np.cos(t) * r, y + np.sin(t) * r], axis=1)


def samples(case):
    from footage import sample_path

    if case == "plane":
        paths = [
            np.array(
                [(-23, -9), (63, -34), (27, 27), (7, 14), (-1, 23), (-1, 2), (-23, -9)]
            ),
            np.array([(-1, 2), (63, -34), (7, 14)]),
            curve(
                (-68, 7),
                ((-59, 14), (-62, 26), (-46, 28)),
                ((-24, 32), (-18, 7), (-34, 10)),
                ((-48, 13), (-37, 35), (-16, 22)),
            ),
            np.array([(-12, 19), (-7, 14)]),
        ]
    elif case == "fish":
        paths = [
            curve(
                (-34, 1),
                ((-7, -29), (26, -28), (47, 0)),
                ((27, 30), (-9, 30), (-34, 1)),
                ((-42, -8), (-53, -14), (-62, -16)),
                ((-55, -1), (-57, 8), (-63, 19)),
                ((-49, 14), (-41, 9), (-34, 1)),
            ),
            curve((18, -17), ((7, -8), (7, 8), (18, 18))),
            ring(30, -5, 3.2),
            curve((32, 6), ((34, 9), (38, 8), (41, 6))),
            ring(53, -13, 4),
            ring(62, -29, 6),
        ]
    elif case == "word":
        paths = [
            # A hooked i, then its dot.
            curve((-57, -7), ((-62, 14), (-70, 34), (-46, 14))),
            curve((-53, -21), ((-56, -19), (-55, -17), (-52, -19))),
            # n with a rising exit.
            curve(
                (-37, -8),
                ((-38, 0), (-43, 16), (-45, 22)),
                ((-39, 6), (-27, -11), (-18, -9)),
                ((-7, -5), (-34, 36), (-4, 16)),
            ),
            # looped k and a separate arm with a long sweep.
            curve(
                (-4, 16), ((9, 4), (41, -29), (26, -32)), ((17, -34), (14, -4), (5, 22))
            ),
            curve(
                (44, -10), ((38, -13), (24, 1), (11, 6)), ((26, 2), (21, 39), (59, 11))
            ),
        ]
    else:
        raise ValueError(case)
    return [
        sample_path(p, 1.5)
        if len(p) > 1 and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > 12
        else sample_path(p, 0.65)
        for p in paths
    ]
