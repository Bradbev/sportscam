"""Fixed regions for the home rink and mount (one rink, one mount: see the design doc).

All coordinates are in the base-rotation full-res frame: the raw 3840x2880 frame rotated by the
calibration's `rotation` (about 35.8 deg) with af.extract_dets.band_matrix(w, h, rotation, 0).
That frame is 4799 px wide; the autotrack detection band is rows 1550-2600 of it.

Measured on 2026-11-08 (docs/shift-tracking/st-regions.jpg).
"""

# The strip the bench spike works on: near ice, the boards, both benches, the middle section.
STRIP = (300, 2050, 4400, 3250)  # x0, y0, x1, y1

# Top rail of the near boards, as (x, y) points; linear in between.
RAIL = [(300, 2470), (1000, 2480), (1800, 2490), (2400, 2495), (3000, 2500), (3600, 2490),
        (4200, 2450), (4400, 2440)]

# Benches along the near boards (x ranges). Which team sits where can change per game;
# the team is decided by jersey colour, not by bench.
BENCH_LEFT = (300, 1850)
MIDDLE = (1850, 2900)  # scorekeeper / penalty box section
BENCH_RIGHT = (2900, 4400)  # far end clipped by the frame corner below ~y 2700 past x 4200


def rail_y(x):
    """y of the boards rail at column x (scalar or numpy array)."""
    import numpy as np
    xs, ys = zip(*RAIL)
    return np.interp(x, xs, ys)


def section(x):
    """'L', 'M' or 'R' for a column."""
    if x < BENCH_LEFT[1]:
        return "L"
    if x < MIDDLE[1]:
        return "M"
    return "R"
