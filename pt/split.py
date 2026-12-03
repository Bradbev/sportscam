"""Player-tracking spike: split tracks where their jersey colour changes.

  python -m pt.split CACHE TRACKER [--min-team 1.0 --min-ref 3.0]

A tracker that swaps from one player to another often swaps across teams (a Shark to a Wookie,
a Wookie to a referee). Each box's torso colour gives its own class: A (light blue), B (black),
R (referee: warm, low-saturation mid grey) or u (unknown, which doesn't vote). Along a track the
classes are smoothed, and the track is cut wherever the smoothed class changes and the new class
lasts. Writes CACHE/tid_<TRACKER>_split.npy.

A first version used st.teams.classify (A, B, other). Every cut that could be checked against
carried-over numbers was false: players at the boards or in the bench shadow lose saturation and
fall to "other" for a few seconds. A Shark keeps its hue (~105) then, so A here only needs
S >= 40, and "other" is split into referee and unknown.

Smoothing, per track in time order:
  1. majority vote of the known classes over a window of WINDOW boxes (~0.5 s at 25 fps); a
     window with none takes the previous label;
  2. runs shorter than --min-team s (--min-ref s for R) are merged into the longer neighbour,
     shortest first. R needs longer: a Wookie under a light can read as referee grey briefly.
The cuts are where the remaining runs meet.
"""

import argparse
import os
import sys

import numpy as np

from st.regions import game_of_cache

WINDOW = 13


def _sharks(h, s, v):
    return (h >= 95) & (h <= 118) & (s >= 40) & (v >= 50)


# Hand-set colour profiles per game folder name (a per-game fitted colour model is a task).
# Each: [(class, rule(h, s, v) -> bool mask)], applied in order to boxes still unknown.
PROFILES = {
    # Sharks light blue; Wookies plain black; referees warm grey, V ~95-170
    "2026-11-08": [
        ("A", _sharks),
        ("B", lambda h, s, v: v < 60),
        ("R", lambda h, s, v: ((h < 30) | (h > 150)) & (s < 60) & (v >= 95)),
    ],
    # Rink Rats: black with a big gold logo, so the torso median is warmer and brighter on the ice
    # (H ~15, S 50-80, V 60-120); the referees are brighter than on 2026-11-08 (V ~140-200).
    "2026-11-22-Sharks": [
        ("A", _sharks),
        ("B", lambda h, s, v: (v < 60) | ((h < 35) & (s >= 45) & (v < 130))),
        ("R", lambda h, s, v: ((h < 30) | (h > 150)) & (s < 55) & (v >= 140)),
    ],
}
DEFAULT_PROFILE = "2026-11-08"


def box_class(hsv, game=None):
    """Per box: 'A' Sharks (light blue), 'B' the opponent, 'R' referee, 'u' unknown, with the
    colour profile of the game folder `game` (default: 2026-11-08's)."""
    name = os.path.basename(os.path.normpath(game)) if game else DEFAULT_PROFILE
    rules = PROFILES.get(name, PROFILES[DEFAULT_PROFILE])
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    out = np.full(len(hsv), "u", "<U1")
    for lab, rule in rules:
        out[rule(h, s, v) & (out == "u")] = lab
    return out


def team_runs(t, team, min_team=1.0, min_ref=3.0):
    """Smoothed runs along one track: list of [label, i0, i1] (row positions, i1 exclusive)."""
    n = len(team)
    if n == 0:
        return []
    half = WINDOW // 2
    labs = np.array(["A", "B", "R"])
    onehot = (team[:, None] == labs[None, :]).astype(np.int32)
    cs = np.vstack([np.zeros((1, 3), np.int32), np.cumsum(onehot, axis=0)])
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    votes = cs[hi] - cs[lo]
    sm = labs[np.argmax(votes, axis=1)].astype("<U1")
    known = votes.sum(axis=1) > 0
    if not known.any():
        return [["u", 0, n]]
    prev = sm[np.argmax(known)]
    for i in range(n):  # windows with no known class take the previous label
        if known[i]:
            prev = sm[i]
        else:
            sm[i] = prev
    runs = []
    for i in range(n):
        if runs and runs[-1][0] == sm[i]:
            runs[-1][2] = i + 1
        else:
            runs.append([sm[i], i, i + 1])

    def dur(r):
        return t[r[2] - 1] - t[r[1]]

    while len(runs) > 1:
        short = [(dur(r), j) for j, r in enumerate(runs)
                 if dur(r) < (min_ref if r[0] == "R" else min_team)]
        if not short:
            break
        _, j = min(short)
        nb = [k for k in (j - 1, j + 1) if 0 <= k < len(runs)]
        k = max(nb, key=lambda k: dur(runs[k]))
        a, b = sorted((j, k))
        runs[a] = [runs[k][0], runs[a][1], runs[b][2]]
        del runs[b]
        # merge equal neighbours created by the merge
        m = []
        for r in runs:
            if m and m[-1][0] == r[0]:
                m[-1][2] = r[2]
            else:
                m.append(r)
        runs = m
    return runs


def split(t, tid, hsv, min_team=1.0, min_ref=3.0, game=None):
    team = box_class(hsv, game)
    out = tid.copy()
    nxt = int(tid.max()) + 1
    cuts = 0
    for k in np.unique(tid[tid >= 0]):
        r = np.nonzero(tid == k)[0]
        r = r[np.argsort(t[r], kind="stable")]
        runs = team_runs(t[r], team[r], min_team, min_ref)
        for lab, i0, i1 in runs[1:]:
            out[r[i0:i1]] = nxt
            nxt += 1
            cuts += 1
    return out, cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("tracker")
    ap.add_argument("--min-team", type=float, default=1.0)
    ap.add_argument("--min-ref", type=float, default=3.0)
    args = ap.parse_args()
    d = np.load(os.path.join(args.cache, "dets.npz"))
    tid = np.load(os.path.join(args.cache, f"tid_{args.tracker}.npy"))
    out, cuts = split(d["t"], tid, d["hsv"], args.min_team, args.min_ref, game_of_cache(args.cache))
    np.save(os.path.join(args.cache, f"tid_{args.tracker}_split.npy"), out)
    print(f"{args.tracker}: {cuts} cuts, {len(np.unique(tid[tid >= 0]))} -> {len(np.unique(out[out >= 0]))} tracks")


if __name__ == "__main__":
    sys.exit(main())
