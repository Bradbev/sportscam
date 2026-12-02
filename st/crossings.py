"""Anonymous board crossings: any track of a team going between the ice and the bench.

These need no jersey number, so they catch line changes the reader can't attribute. The ledger
uses them as the only well-supported places for a numbered player's on/off switch: a player lost
on the ice stays on until a crossing of their team explains them leaving.

Two kinds of evidence, per team (team from the track's colour):
  flip     one track's zone goes ice -> bench (off) or bench -> ice (on), "unknown" rows skipped,
           with at most MAX_FLIP_GAP s between the two sightings, or up to MAX_THROUGH s when the
           track was followed through the boards zone without a break (standing at the door)
  handoff  a track ends on one side and a new track of the same team starts on the other side
           within HANDOFF_S s and HANDOFF_DX px (the tracker often loses a player going over the
           boards)
Events closer than MERGE_S s (same team, direction, within HANDOFF_DX) are merged.

Also: the per-second count of each team's tracks seen on the ice (a hint only: it includes the
goalie, and referees in dark pants can classify as the dark team).
"""

import os

import numpy as np

from .ledger import zone_of

MAX_FLIP_GAP = 3.0
MAX_THROUGH = 10.0
HANDOFF_S = 2.5
HANDOFF_DX = 250
MERGE_S = 1.0


def _side_runs(tr, z, tid):
    """Rows of a track with a definite side (ice/bench), in time order, and whether the track
    was seen without a break (no gap over 0.5 s) between each side row and the next."""
    r = tr.rows(tid)
    r = r[np.argsort(tr.t[r])]
    side = np.nonzero(z[r] != "unknown")[0]
    brk = np.concatenate([[0], np.cumsum(np.diff(tr.t[r]) > 0.5)])
    cont = brk[side[1:]] == brk[side[:-1]] if len(side) > 1 else np.zeros(0, bool)
    return r[side], cont


def events(tr):
    """{team: {"on": [(t, x, kind)], "off": [...]}} sorted by time; t absolute seconds."""
    z = zone_of(tr, np.arange(len(tr.t)))
    fx, _ = tr.feet(np.arange(len(tr.t)))
    raw = {"A": [], "B": []}
    ends, starts = [], []
    for tid in tr.ids:
        team = tr.team_of(tid)
        if team not in raw:
            continue
        r, cont = _side_runs(tr, z, tid)
        if len(r) == 0:
            continue
        for p, q, c in zip(r[:-1], r[1:], cont):
            dt = tr.t[q] - tr.t[p]
            if z[p] != z[q] and (dt <= MAX_FLIP_GAP or (c and dt <= MAX_THROUGH)):
                raw[team].append((0.5 * (tr.t[p] + tr.t[q]), "off" if z[q] == "bench" else "on",
                                  float(fx[q]), "flip"))
        ends.append((tr.t[r[-1]], team, z[r[-1]], fx[r[-1]], tid))
        starts.append((tr.t[r[0]], team, z[r[0]], fx[r[0]], tid))
    starts.sort()
    st_t = np.array([s[0] for s in starts])
    for t, team, zone, x, tid in ends:
        lo, hi = np.searchsorted(st_t, [t, t + HANDOFF_S])
        for t2, team2, zone2, x2, tid2 in starts[lo:hi]:
            if tid2 != tid and team2 == team and zone2 != zone and abs(x2 - x) <= HANDOFF_DX:
                raw[team].append((0.5 * (t + t2), "off" if zone2 == "bench" else "on", float(x2), "handoff"))
                break
    out = {}
    for team, evs in raw.items():
        out[team] = {"on": [], "off": []}
        for d in ("on", "off"):
            for t, _, x, kind in sorted(e for e in evs if e[1] == d):
                prev = out[team][d]
                if prev and t - prev[-1][0] <= MERGE_S and abs(x - prev[-1][1]) <= HANDOFF_DX:
                    continue
                prev.append((round(t, 1), round(x), kind))
    return out


def seen_on_ice(tr, t0, t1, fps, icemask_dir=None):
    """{team: per-second median count of that team's tracks with feet on the ice}."""
    rows = np.arange(len(tr.t))
    z = zone_of(tr, rows)
    fx, fy = tr.feet(rows)
    ok = z == "ice"
    if icemask_dir and os.path.exists(os.path.join(icemask_dir, "ice_edges.npz")):
        e = np.load(os.path.join(icemask_dir, "ice_edges.npz"))
        top = e["top"] + int(e["band0"])
        ok &= fy > top[np.clip(fx.astype(int), 0, len(top) - 1)] - 10
    team = np.array([tr.team_of(t) for t in tr.tid])
    n = int(round(t1 - t0))
    frames = int(n * fps)
    out = {}
    for T in ("A", "B"):
        f = tr.frame[ok & (team == T)]
        c = np.bincount(f[f < frames], minlength=frames).astype(float)
        out[T] = np.median(c.reshape(n, -1), axis=1).tolist()
    return out
