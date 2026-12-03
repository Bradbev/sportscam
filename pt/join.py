"""Player-tracking spike: join tracklets offline into longer tracks.

  python -m pt.join CACHE TRACKER [--max-gap 5] [--w-app 1.0] [--accept 1.5]

Input: a tracker's colour-cut tracklets (pt.split), which break often but rarely swap. Output:
CACHE/tid_<TRACKER>_join.npy, plus CACHE/join_<TRACKER>.json (every join with its costs and,
from carried-over numbers, whether it was right).

Every tracklet END may join at most one later tracklet START (and each start at most one end),
chosen as one global min-cost assignment (Hungarian), so joins compete for the best partner.

Candidates (all must hold):
  - both tracklets are players: smoothed jersey class A or B, the same for both
    (pt.split.box_class), and at least half their boxes on the ice or the bench
  - the start comes 0 < gap <= --max-gap s after the end
  - the start's feet are reachable: within REACH_M + MAX_SPEED * gap metres of where the end
    was heading. Pixels become metres through the box height (a skater is ~SKATER_M tall), which
    absorbs most of the perspective and lens distortion without a rink calibration.
Cost (lower is better):
    motion   distance from the predicted point, metres, divided by (1 + gap): uncertainty grows
             with the gap
  + GAP_W * gap
  + w_app * (1 - cosine) of the appearance means (pt.embed) of the end's last and the start's
             first boxes (up to 1.5 s each, clean boxes first)
A pair is joined only if its cost is below --accept (leaving it unjoined costs that much), and
only if it beats every other option of its end and of its start by --margin (in a crowd several
fit about equally; those are left for later evidence).
"""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from st.regions import game_of_cache

from .split import box_class, team_runs

SKATER_M = 1.8  # a skater's box is about this tall, in metres
MAX_SPEED = 9.0  # m/s; a fast skater is ~8-9 m/s
REACH_M = 2.0  # slack at gap 0 (box jitter, crouching, partial boxes)
GAP_W = 0.3
END_S = 0.6  # the end/start velocity is fitted over this much of the tracklet
APP_S = 1.5
LABEL_NEAR = 2.0  # join truth: carried-over numbers within this many s of the join


class Tracklet:
    __slots__ = ("id", "rows", "team", "t0", "t1", "p0", "p1", "v0", "v1", "m0", "m1", "e0", "e1", "z0", "z1")


def fit(t, x, y, m, at_end):
    """Position and velocity (metres-based, but in pixel units scaled per box) at one end."""
    sel = (t >= t[-1] - END_S) if at_end else (t <= t[0] + END_S)
    tt, xx, yy = t[sel], x[sel], y[sel]
    p = np.array([xx[-1], yy[-1]]) if at_end else np.array([xx[0], yy[0]])
    if len(tt) >= 3 and tt[-1] - tt[0] > 0.15:
        v = np.array([np.polyfit(tt, xx, 1)[0], np.polyfit(tt, yy, 1)[0]])
    else:
        v = np.zeros(2)
    sp = np.linalg.norm(v) * m  # px/s * m/px
    if sp > MAX_SPEED:
        v *= MAX_SPEED / sp
    return p, v


def build(d, tid, cls, zone, emb, has_emb, clean):
    t, box = d["t"], d["box"]
    fx = 0.5 * (box[:, 0] + box[:, 2])
    fy = box[:, 3]
    h = box[:, 3] - box[:, 1]
    out = []
    for k in np.unique(tid[tid >= 0]):
        r = np.nonzero(tid == k)[0]
        r = r[np.argsort(t[r], kind="stable")]
        if len(r) < 5:
            continue
        runs = team_runs(t[r], cls[r])
        team = runs[0][0] if len(runs) == 1 else max(runs, key=lambda x: x[2] - x[1])[0]
        if team not in ("A", "B"):
            continue
        if np.mean((zone[r] == "ice") | (zone[r] == "bench")) < 0.5:
            continue
        tr = Tracklet()
        tr.id, tr.rows, tr.team = int(k), r, team
        tr.t0, tr.t1 = float(t[r[0]]), float(t[r[-1]])
        tr.z0, tr.z1 = str(zone[r[0]]), str(zone[r[-1]])
        tr.m0 = SKATER_M / max(np.median(h[r[:10]]), 10)
        tr.m1 = SKATER_M / max(np.median(h[r[-10:]]), 10)
        tr.p0, tr.v0 = fit(t[r], fx[r], fy[r], tr.m0, False)
        tr.p1, tr.v1 = fit(t[r], fx[r], fy[r], tr.m1, True)

        def app(rows):
            g = rows[has_emb[rows] & clean[rows]]
            if len(g) < 3:
                g = rows[has_emb[rows]]
            if not len(g):
                return None
            v = emb[g].astype(np.float32).mean(axis=0)
            return v / (np.linalg.norm(v) + 1e-9)
        tr.e0 = app(r[t[r] <= tr.t0 + APP_S])
        tr.e1 = app(r[t[r] >= tr.t1 - APP_S])
        out.append(tr)
    return out


def costs(trs, max_gap, w_app, ice_only=False):
    """Candidate (end i, start j) -> cost and its parts. ice_only: both the end and the start
    must be on the ice (no joins at the boards or on the benches)."""
    starts = sorted(range(len(trs)), key=lambda j: trs[j].t0)
    s_t0 = np.array([trs[j].t0 for j in starts])
    cand = {}
    for i, a in enumerate(trs):
        lo = np.searchsorted(s_t0, a.t1, side="right")
        hi = np.searchsorted(s_t0, a.t1 + max_gap, side="right")
        for j in starts[lo:hi]:
            b = trs[j]
            if b.team != a.team or j == i:
                continue
            if ice_only and (a.z1 != "ice" or b.z0 != "ice"):
                continue
            gap = b.t0 - a.t1
            m = 0.5 * (a.m1 + b.m0)
            pred = a.p1 + a.v1 * gap
            dist = np.linalg.norm(b.p0 - pred) * m
            if dist > REACH_M + MAX_SPEED * gap:
                continue
            motion = dist / (1 + gap)
            app = 1 - float(a.e1 @ b.e0) if a.e1 is not None and b.e0 is not None else 0.25
            cand[(i, j)] = (motion + GAP_W * gap + w_app * app, motion, gap, app, dist)
    return cand


def run(cache, tracker, max_gap=5.0, w_app=1.0, accept=1.5, ident=None, margin=0.0, ice_only=False,
        accept_unique=None, suffix=""):
    from .swaps import contacts
    d = np.load(os.path.join(cache, "dets.npz"))
    tid = np.load(os.path.join(cache, f"tid_{tracker}.npy"))
    emb = np.load(os.path.join(cache, "emb.npy"))
    has_emb = np.abs(emb).sum(axis=1) > 0
    cls = box_class(d["hsv"], game_of_cache(cache))
    from .score import Cache
    zone = Cache(cache).zone
    _, clean = contacts(d["frame"], d["box"], tid, cls, 1.1)  # only the clean flags
    trs = build(d, tid, cls, zone, emb, has_emb, clean)
    cand = costs(trs, max_gap, w_app, ice_only)
    n = len(trs)
    big = 1e6
    C = np.full((n, n), big)
    for (i, j), c in cand.items():
        C[i, j] = c[0]
    if accept_unique:
        # A pair that is the only candidate of its end and of its start is accepted up to
        # accept_unique: nothing else could explain either side.
        ne = Counter(i for i, _ in cand)
        ns = Counter(j for _, j in cand)
        for (i, j), c in cand.items():
            if ne[i] == 1 and ns[j] == 1 and c[0] < accept_unique:
                C[i, j] = min(c[0], 0.99 * accept)
    # "no join" options: end i matched to dummy i, start j matched to dummy j. Leaving a pair
    # unjoined uses both dummies, so each costs accept / 2.
    full = np.full((2 * n, 2 * n), big)
    full[:n, :n] = C
    full[:n, n:] = np.where(np.eye(n, dtype=bool), accept / 2, big)
    full[n:, :n] = np.where(np.eye(n, dtype=bool), accept / 2, big)
    full[n:, n:] = 0
    ri, ci = linear_sum_assignment(full)
    nxt = {}
    log = []
    dropped = 0
    for i, j in zip(ri, ci):
        if i < n and j < n and C[i, j] < big:
            # Ambiguity: the join must beat every other option of its end and of its start by
            # `margin`, or it's left for later evidence (a number read, the head count).
            alt = min(np.min(np.delete(C[i], j)), np.min(np.delete(C[:, j], i)))
            if alt < C[i, j] + margin:
                dropped += 1
                continue
            nxt[i] = j
            c = cand[(i, j)]
            rec = {"end": trs[i].id, "start": trs[j].id, "t_end": trs[i].t1, "t_start": trs[j].t0,
                   "team": trs[i].team, "cost": c[0], "motion": c[1], "gap": c[2], "app": c[3], "dist_m": c[4],
                   "alt": float(alt) if alt < big else None}
            re_, rs_ = trs[i].rows, trs[j].rows
            rec["zone"] = str(zone[re_[-1]])
            if ident is not None:
                # numbers read within LABEL_NEAR s of the join on each side: an older read could
                # predate an unseen swap inside the tracklet
                le = [x for x in ident[re_][d["t"][re_] >= trs[i].t1 - LABEL_NEAR] if x]
                ls = [x for x in ident[rs_][d["t"][rs_] <= trs[j].t0 + LABEL_NEAR] if x]
                if le and ls:
                    a, b = le[-1], ls[0]
                    rec["truth"] = "right" if a == b else "wrong"
                    rec["labels"] = [a, b]
                else:
                    rec["truth"] = "unknown"
            log.append(rec)
    # chains -> new ids
    out = tid.copy()
    prev = {j: i for i, j in nxt.items()}
    for i in range(n):
        if i in prev:
            continue
        k, root = i, trs[i].id
        while k in nxt:
            k = nxt[k]
            out[trs[k].rows] = root
    np.save(os.path.join(cache, f"tid_{tracker}_join{suffix}.npy"), out)
    json.dump(log, open(os.path.join(cache, f"join_{tracker}{suffix}.json"), "w"), indent=0)
    print(f"{tracker}: {n} player tracklets, {len(cand)} candidate joins, {len(log)} joined, {dropped} left as ambiguous")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("tracker")
    ap.add_argument("--max-gap", type=float, default=5.0)
    ap.add_argument("--w-app", type=float, default=1.0)
    ap.add_argument("--accept", type=float, default=1.5)
    ap.add_argument("--margin", type=float, default=0.0, help="a join must beat its alternatives by this")
    ap.add_argument("--ice-only", action="store_true", help="join only where both ends are on the ice")
    ap.add_argument("--accept-unique", type=float, default=None,
                    help="accept a join up to this cost when it is the only candidate of both its end and start")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--labels", default=None, help="bench-spike cache for join truth (default: pt.swaps.LABELS)")
    args = ap.parse_args()
    from .swaps import LABELS
    from .score import Cache, transfer_labels
    ident = transfer_labels(Cache(args.cache), args.labels or LABELS)
    log = run(args.cache, args.tracker, args.max_gap, args.w_app, args.accept, ident, args.margin, args.ice_only,
              args.accept_unique, args.suffix)
    tr = Counter(r["truth"] for r in log)
    print(f"joins checkable by numbers: right {tr['right']}, wrong {tr['wrong']} (unknown {tr['unknown']})")
    for lo, hi in ((0, 0.5), (0.5, 1.5), (1.5, 3), (3, 99)):
        s = [r for r in log if lo <= r["gap"] < hi]
        c = Counter(r["truth"] for r in s)
        print(f"  gap {lo}-{hi} s: {len(s)} joins, right {c['right']}, wrong {c['wrong']}")


if __name__ == "__main__":
    sys.exit(main())
