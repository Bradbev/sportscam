"""Load bench tracks and classify each track's team from torso colour.

Team colours for 2026-11-08: Sharks light blue, Wookies black. Referees are striped
(black/white), which reads as low saturation with a mid value. Rules are deliberately simple
for the spike; a per-game 2-cluster fit is the obvious next step.
"""

import json
import os

import numpy as np

from .regions import STRIP, game_of_cache, game_rail


class Tracks:
    """strip: the strip the boxes are relative to (meta.json); rail_y: the game's boards rail."""

    def __init__(self, d, strip=STRIP, rail_y=None):
        self.strip = tuple(strip)
        self.rail_y = rail_y or game_rail(None)
        self.t = d["t_ms"] / 1000.0
        self.frame = d["frame"]
        self.tid = d["tid"]
        self.box = d["box"]
        self.conf = d["conf"]
        self.hsv = d["hsv"]
        self.ids = np.unique(self.tid)
        self._team = {}
        for t in self.ids:
            m = self.tid == t
            self._team[int(t)] = classify(np.median(self.hsv[m], axis=0))

    def rows(self, tid):
        return np.nonzero(self.tid == tid)[0]

    def span(self, tid):
        m = self.tid == tid
        return self.t[m].min(), self.t[m].max()

    def team_of(self, tid):
        return self._team.get(int(tid), "other")

    def feet(self, i):
        """Feet (x, y) of row i in base-rotation frame coordinates."""
        b = self.box[i]
        return 0.5 * (b[..., 0] + b[..., 2]) + self.strip[0], b[..., 3] + self.strip[1]


def classify(hsv):
    """'A' light blue (Sharks), 'B' black (Wookies), 'other'."""
    h, s, v = hsv
    if 95 <= h <= 115 and s >= 80 and v >= 50:  # light blue; darker in the bench shadow
        return "A"
    if v < 60:
        return "B"
    return "other"


def load_tracks(cache):
    """A bench cache's tracks, with the strip it was cut with and its game's rail."""
    mp = os.path.join(cache, "meta.json")
    strip = json.load(open(mp)).get("strip", STRIP) if os.path.exists(mp) else STRIP
    return Tracks(np.load(os.path.join(cache, "tracks.npz")), strip, game_rail(game_of_cache(cache)))
