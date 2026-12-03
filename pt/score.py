"""Player-tracking spike: score trackers on the cached detections.

  python -m pt.score CACHE [--labels BENCH_CACHE] [--trackers a,b,...]

No new ground truth. Identity labels are carried over from the bench spike: its by-eye
labels.json names the jersey number of its 10 fps ByteTrack tracks on the near strip. Every
0.2 s, a 10 fps frame and a 25 fps frame coincide; a labelled bench-spike box there is matched to
a box of ours (IoU >= 0.5), which then carries that identity. So identities are known only near
the camera (benches, boards, near ice), and only where the bench spike labelled them.

Measures, per tracker:
  tracks        tracks with >= 1 s on the ice, and their median on-ice duration
  breaks/min    per team: an on-ice track starting or ending away from the bench and the region
                edges, per minute; each break of a player's track makes one of each
  swaps         tracks that carry two identities (>= 3 labelled boxes each): an ID switch
  team swaps    tracks whose smoothed jersey colour changes class (Shark, Wookie, referee) for
                good (pt.split's rule), over the whole ice: swaps across teams, seen anywhere
  frags/player  distinct tracks per labelled identity per minute
  shift hold    for each shift in truth.json: the track carrying the player when they step on
                (labelled within 3 s of the "on" time), and how long it lasts into the shift.
                "held" = it reaches the "off" time and its labels never name someone else
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

from st.regions import game_of_cache, rail_from_edges

from .split import box_class, team_runs

ICE_MARGIN, BENCH_MARGIN = 25, 150


class Cache:
    def __init__(self, cache):
        self.dir = cache
        d = np.load(os.path.join(cache, "dets.npz"))
        self.frame, self.t, self.box, self.conf, self.hsv = d["frame"], d["t"], d["box"], d["conf"], d["hsv"]
        self.meta = json.load(open(os.path.join(cache, "meta.json")))
        x0, y0 = self.meta["region"][:2]
        self.fx = 0.5 * (self.box[:, 0] + self.box[:, 2]) + x0  # feet, base-rotation frame
        self.fy = self.box[:, 3] + y0
        self.zone = self._zones()
        self.cls = box_class(self.hsv, game_of_cache(cache))

    def _zones(self):
        e = np.load(os.path.join(game_of_cache(self.dir), "autotrack_cache", "icemask", "ice_edges.npz"))
        xi = np.clip(self.fx.astype(int), 0, len(e["top"]) - 1)
        top = e["top"][xi] + float(e["band0"])
        ry = rail_from_edges(self.fx, e)  # the game's own boards rail (st.regions)
        z = np.full(len(self.fx), "other", "<U5")
        z[(self.fy > top - 10) & (self.fy < ry - ICE_MARGIN)] = "ice"
        z[self.fy > ry + BENCH_MARGIN] = "bench"
        return z


def transfer_labels(c, bench_cache):
    """Identity ('A#17') per detection row, '' where unknown. All '' when there are no labels for
    this game: no bench cache given, it has no labels.json, or it belongs to another game."""
    game = lambda p: os.path.normcase(os.path.abspath(os.path.dirname(os.path.dirname(p))))
    if (not bench_cache or not os.path.exists(os.path.join(bench_cache, "labels.json"))
            or game(bench_cache) != game(c.dir)):
        return np.full(len(c.frame), "", "<U6")
    d = np.load(os.path.join(bench_cache, "tracks.npz"))
    bm = json.load(open(os.path.join(bench_cache, "meta.json")))
    sx, sy = bm["strip"][:2]
    rx, ry = c.meta["region"][:2]
    labels = {int(k): (v if isinstance(v, list) else [v]) for k, v in
              json.load(open(os.path.join(bench_cache, "labels.json"))).items()}
    fps, start = c.meta["fps"], c.meta["start"]
    by_frame = defaultdict(list)
    for i, f in enumerate(c.frame):
        by_frame[int(f)].append(i)
    ident = np.full(len(c.frame), "", "<U6")
    t = d["t_ms"] / 1000.0
    for j in range(len(t)):
        segs = labels.get(int(d["tid"][j]))
        if not segs:
            continue
        lab = None
        for s in segs:
            if s.get("from", -1e9) <= t[j] <= s.get("to", 1e9) and s.get("number"):
                lab = f"{s['team']}#{s['number']}"
        if lab is None:
            continue
        kf = (t[j] - start) * fps
        k = int(round(kf))
        if abs(kf - k) > 0.02 or k not in by_frame:
            continue
        b = d["box"][j] + np.array([sx - rx, sy - ry, sx - rx, sy - ry], np.float32)
        rows = np.array(by_frame[k])
        bb = c.box[rows]
        ix = np.clip(np.minimum(bb[:, 2], b[2]) - np.maximum(bb[:, 0], b[0]), 0, None)
        iy = np.clip(np.minimum(bb[:, 3], b[3]) - np.maximum(bb[:, 1], b[1]), 0, None)
        inter = ix * iy
        iou = inter / ((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        m = int(np.argmax(iou))
        if iou[m] >= 0.5:
            ident[rows[m]] = lab
    return ident


def score(c, tid, ident, truth, edge_px=150, verbose=False):
    dur = c.t.max() - c.t.min()
    out = {}
    tracks = {}
    for k in np.unique(tid[tid >= 0]):
        r = np.nonzero(tid == k)[0]
        r = r[np.argsort(c.t[r])]
        tracks[int(k)] = r
    # on-ice tracks and breaks
    ice_d, breaks = [], Counter()
    w = c.meta["region"][2]
    for k, r in tracks.items():
        ice = r[c.zone[r] == "ice"]
        if len(ice) < 25:
            continue
        ice_d.append(c.t[ice[-1]] - c.t[ice[0]])
        runs = team_runs(c.t[r], c.cls[r])  # the game's colour profile; the longest run decides
        team = max(runs, key=lambda x: x[2] - x[1])[0]
        if team not in ("A", "B"):
            continue
        for end, ok_t in ((r[0], c.t[r[0]] > c.t.min() + 0.5), (r[-1], c.t[r[-1]] < c.t.max() - 0.5)):
            if ok_t and c.zone[end] == "ice" and edge_px < c.fx[end] < w - edge_px:
                breaks[team] += 1
    out["tracks"] = len(ice_d)
    out["median_ice_s"] = float(np.median(ice_d)) if ice_d else 0.0
    for team in "AB":
        out[f"breaks_per_min_{team}"] = breaks[team] / 2 / (dur / 60)
    # swaps and fragments from labels
    lab = ident != ""
    swaps = 0
    for k, r in tracks.items():
        cnt = Counter(ident[r][ident[r] != ""])
        if sum(1 for v in cnt.values() if v >= 3) >= 2:
            swaps += 1
    out["swaps"] = swaps
    tswaps = 0
    for k, r in tracks.items():
        if len(r) >= 25 and (c.zone[r] == "ice").any():
            tswaps += len(team_runs(c.t[r], c.cls[r])) > 1
    out["team_swaps"] = tswaps
    per_id = defaultdict(set)
    for i in np.nonzero(lab & (tid >= 0))[0]:
        per_id[ident[i]].add(int(tid[i]))
    out["frags_per_player_min"] = float(np.mean([len(v) for v in per_id.values()])) / (dur / 60) if per_id else 0
    # shift hold
    holds, held, n = [], 0, 0
    if truth:
        tmin, tmax = c.t.min(), c.t.max()
        for pid, p in truth["players"].items():
            for s in p["shifts"]:
                on, off = s["on"], s["off"]
                if on <= tmin + 1 or off - on < 10 or on > tmax - 10:
                    continue
                cand = np.nonzero((ident == pid) & (np.abs(c.t - on) <= 3) & (tid >= 0))[0]
                n += 1
                if not len(cand):
                    holds.append(0.0)
                    if verbose:
                        print(f"  {pid} {on:.0f}-{off:.0f}: no labelled track at the on time")
                    continue
                best = 0.0
                full = False
                for k in set(tid[cand].tolist()):
                    r = tracks[k]
                    others = set(ident[r][(ident[r] != "") & (ident[r] != pid)].tolist())
                    end = c.t[r[-1]]
                    if others:  # stop the hold at the first box labelled as someone else
                        bad = r[(ident[r] != "") & (ident[r] != pid)]
                        bad = bad[c.t[bad] > on]
                        if len(bad):
                            end = min(end, c.t[bad[0]])
                    h = min(end, off, tmax) - on
                    if h > best:
                        best = h
                        full = end >= min(off, tmax) - 3 and not others
                holds.append(max(best, 0.0))
                held += full
                if verbose:
                    print(f"  {pid} {on:.0f}-{off:.0f}: held {best:.0f}s{' FULL' if full else ''}")
    out["shifts"] = n
    out["shift_hold_median_s"] = float(np.median(holds)) if holds else 0.0
    out["shifts_fully_held"] = held
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--labels", default=r"D:\RawVideo\2026-11-08\shift_cache\bench_930_1230")
    ap.add_argument("--trackers", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    c = Cache(args.cache)
    ident = transfer_labels(c, args.labels)
    print(f"{(ident != '').sum()} boxes carry a carried-over identity, {len(set(ident) - {''})} identities")
    tp = os.path.join(args.labels, "truth.json")
    truth = json.load(open(tp)) if (ident != "").any() and os.path.exists(tp) else None  # same game only
    names = args.trackers.split(",") if args.trackers else sorted(
        f[4:-4] for f in os.listdir(args.cache) if f.startswith("tid_") and f.endswith(".npy"))
    rows = []
    for name in names:
        tid = np.load(os.path.join(args.cache, f"tid_{name}.npy"))
        if args.verbose:
            print(name)
        rows.append((name, score(c, tid, ident, truth, verbose=args.verbose)))
    keys = list(rows[0][1])
    print("tracker      " + " ".join(f"{k[:14]:>14}" for k in keys))
    for name, s in rows:
        print(f"{name:<12} " + " ".join(f"{s[k]:>14.2f}" if isinstance(s[k], float) else f"{s[k]:>14}" for k in keys))


if __name__ == "__main__":
    sys.exit(main())
