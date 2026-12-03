"""Regions for the home rink: the near boards rail, the bench strip and the bench sections.

All coordinates are in the base-rotation full-res frame: the raw 3840x2880 frame rotated by the
calibration's `rotation` with af.extract_dets.band_matrix(w, h, rotation, 0). That frame is
~4799 px wide; the autotrack detection band is rows 1550-2600 of it.

The constants were measured on 2026-11-08 (docs/shift-tracking/st-regions.jpg). The rink and
mount are the same each game, but the camera's tilt and rotation move a little between games:
on 2026-11-22 the rail is ~165 px higher in the frame. So the per-game positions come from the
game's own autotrack ice mask (af.icemask: the bottom edge of the ice, i.e. the foot of the near
boards), with the rail at a fixed per-column offset from it, measured on 2026-11-08:

  game_rail(game_dir)   -> rail_y(x) for that game
  game_strip(game_dir)  -> STRIP moved up or down with that game's rail

A game without an ice mask falls back to the 2026-11-08 constants.
"""

import os

import numpy as np

# 2026-11-08 constants
# The strip the bench spike works on: near ice, the boards, both benches, the middle section.
STRIP = (300, 2050, 4400, 3250)  # x0, y0, x1, y1

# Top rail of the near boards, as (x, y) points; linear in between.
RAIL = [(300, 2470), (1000, 2480), (1800, 2490), (2400, 2495), (3000, 2500), (3600, 2490),
        (4200, 2450), (4400, 2440)]

# Benches along the near boards (x ranges). Which team sits where can change per game;
# the team is decided by jersey colour, not by bench. Not moved per game (the horizontal shift
# between games is small next to these ranges).
BENCH_LEFT = (300, 1850)
MIDDLE = (1850, 2900)  # scorekeeper / penalty box section
BENCH_RIGHT = (2900, 4400)  # far end clipped by the frame corner below ~y 2700 past x 4200

# RAIL minus the 2026-11-08 ice-mask bottom edge, per column.
RAIL_OFF_X = [0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000,
              3200, 3400, 3600, 3800, 4000, 4200, 4400, 4600, 4798]
RAIL_OFF_Y = [92, 78, 65, 54, 42, 30, 20, 11, 5, 0, -3, -5, -4, -2, 2, 8, 11, 16, 23, 22, 23, 27, 34, 50, 66]


def rail_y(x):
    """y of the boards rail at column x (scalar or numpy array), 2026-11-08 constants."""
    xs, ys = zip(*RAIL)
    return np.interp(x, xs, ys)


def rail_from_edges(x, edges):
    """y of the rail at column x, from one game's ice edges (af.icemask ice_edges.npz)."""
    bot = edges["bot"]
    xi = np.clip(np.asarray(x).astype(int), 0, len(bot) - 1)
    return bot[xi] + float(edges["band0"]) + np.interp(x, RAIL_OFF_X, RAIL_OFF_Y)


def _edges(game_dir):
    p = os.path.join(game_dir, "autotrack_cache", "icemask", "ice_edges.npz") if game_dir else None
    return dict(np.load(p)) if p and os.path.exists(p) else None


def game_rail(game_dir):
    """rail_y(x) for one game: from its ice mask, or the 2026-11-08 constants without one."""
    e = _edges(game_dir)
    if e is None:
        return rail_y
    return lambda x: rail_from_edges(x, e)


def game_strip(game_dir):
    """STRIP moved vertically by this game's rail shift (median over the middle section, which no
    one stands in front of)."""
    rail = game_rail(game_dir)
    xs = np.arange(MIDDLE[0], MIDDLE[1], 50)
    dy = int(round(float(np.median(rail(xs) - rail_y(xs)))))
    return (STRIP[0], STRIP[1] + dy, STRIP[2], STRIP[3] + dy)


def game_of_cache(cache):
    """The game folder of a cache folder (GAME/shift_cache/<name> or GAME/track_cache/<name>)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(cache)))


def section(x):
    """'L', 'M' or 'R' for a column."""
    if x < BENCH_LEFT[1]:
        return "L"
    if x < MIDDLE[1]:
        return "M"
    return "R"
