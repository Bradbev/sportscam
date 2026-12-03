"""Bench ledger: on/off-ice timelines from tracks whose number is known.

  python -m st.ledger CACHE_DIR [--labels labels.json] [--out ledger.json]

labels.json maps track id -> {"team": "A"|"B", "number": "17", "from": t0, "to": t1} or a list of
those, when one track is really several people over time (an id switch). Numbers come from a
reader (for the spike: read by eye from st.sheets contact sheets).

Every labelled row gets a zone from where its feet are against the boards rail:
  ice      feet clearly above the rail line (on the ice side)
  bench    feet well below the rail (BENCH_MARGIN): YOLO boxes bench players down to their
           (hidden) feet, ~340 px below the rail
  unknown  in between: skaters right at the boards, people leaning over; no evidence
Per second, each number's zone is the majority over its rows. On/off is then: on where seen on
ice, off where seen on the bench, and gaps filled from both sides (a switch between them is
placed at the middle of the gap, or at the frame where a single track crossed the rail).
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from .teams import load_tracks

ICE_MARGIN = 25  # px above the rail line for "on the ice"
BENCH_MARGIN = 150  # px below the rail line for "on the bench" (bench players' feet: median ~340 below;
# skaters at the boards reach up to ~100 below through perspective). In between: no evidence.


def zone_of(tr, rows):
    fx, fy = tr.feet(rows)
    ry = tr.rail_y(fx)  # the game's own rail (st.regions.game_rail)
    return np.where(fy < ry - ICE_MARGIN, "ice", np.where(fy > ry + BENCH_MARGIN, "bench", "unknown"))


def default_labels(cache):
    """By-eye labels.json if there is one, else the reader's autolabels.json (or None)."""
    for name in ("labels.json", "autolabels.json"):
        if os.path.exists(os.path.join(cache, name)):
            return os.path.join(cache, name)
    return None


def load_labels(path):
    raw = json.load(open(path))
    out = {}
    for k, v in raw.items():
        out[int(k)] = v if isinstance(v, list) else [v]
    return out


def number_rows(tr, labels):
    """(team, number) -> row indices."""
    by = defaultdict(list)
    for tid, segs in labels.items():
        rows = tr.rows(tid)
        for s in segs:
            if not s.get("number"):
                continue
            r = rows[(tr.t[rows] >= s.get("from", -1e9)) & (tr.t[rows] <= s.get("to", 1e9))]
            by[(s["team"], str(s["number"]))].extend(r.tolist())
    return {k: np.array(sorted(v)) for k, v in by.items()}


def timeline(tr, rows, t0, t1):
    """Per-second state array over [t0, t1): 1 on, 0 off, -1 unknown; plus crossing times."""
    n = int(np.ceil(t1 - t0))
    z = zone_of(tr, rows)
    sec = np.clip((tr.t[rows] - t0).astype(int), 0, n - 1)
    ice = np.bincount(sec, weights=(z == "ice"), minlength=n)
    bench = np.bincount(sec, weights=(z == "bench"), minlength=n)
    st = np.full(n, -1)
    st[ice > bench] = 1
    st[bench > ice] = 0
    # crossings seen inside one track: zone flips between consecutive rows of the same track
    cross = []
    tids = tr.tid[rows]
    for tid in np.unique(tids):
        m = tids == tid
        zz, tt = z[m], tr.t[rows][m]
        flips = np.nonzero(zz[1:] != zz[:-1])[0]
        cross += [(float(tt[i + 1]), zz[i + 1]) for i in flips]
    return st, sorted(cross)


def fill(st, period_start=True):
    """Fill unknown seconds: same state on both sides -> that state; else switch at the midpoint.

    Before the first sighting: if t0 is a period start and the player is first seen on the bench,
    they must have started on the ice (at a period start everyone is on the ice or on the bench,
    and the bench is where reads are easy), so their first shift runs from t0 until then.
    """
    st = st.copy()
    known = np.nonzero(st >= 0)[0]
    if len(known) == 0:
        return st
    st[:known[0]] = 1 if (period_start and st[known[0]] == 0) else st[known[0]]
    st[known[-1] + 1:] = st[known[-1]]
    for a, b in zip(known[:-1], known[1:]):
        if b - a > 1:
            mid = (a + b + 1) // 2
            st[a + 1:mid] = st[a]
            st[mid:b] = st[b]
    return st


def debounce(st, min_run=3):
    """Remove runs shorter than min_run seconds (single-frame zone flickers at the boards)."""
    st = st.copy()
    changed = True
    while changed:
        changed = False
        runs = np.split(np.arange(len(st)), np.nonzero(np.diff(st))[0] + 1)
        for k, r in enumerate(runs):
            if 0 < k < len(runs) - 1 and len(r) < min_run:
                st[r] = st[runs[k - 1][0]]
                changed = True
                break
    return st


def shifts(st, t0):
    out = []
    on = None
    for i, s in enumerate(np.append(st, 0)):
        if s == 1 and on is None:
            on = i
        elif s != 1 and on is not None:
            out.append((t0 + on, t0 + i))
            on = None
    return out


def gaps(raw, period_start=True):
    """Unknown runs whose ends disagree (or the leading run): (a, b, left_state, right_state).

    The switch from left_state to right_state can be anywhere in [a, b+1]. A leading run at a
    period start may hold the opposite of the first sighting (on, if first seen on the bench)."""
    out = []
    known = np.nonzero(raw >= 0)[0]
    if len(known) == 0:
        return out
    if known[0] > 0 and period_start:
        out.append((0, known[0] - 1, 1 - raw[known[0]], raw[known[0]]))
    for a, b in zip(known[:-1], known[1:]):
        if b - a > 1 and (raw[a] != raw[b] or raw[a] == 0):
            out.append((a + 1, b - 1, raw[a], raw[b]))
    if known[-1] < len(raw) - 1:  # trailing run: may come off (or go on) unseen before the end
        out.append((known[-1] + 1, len(raw) - 1, raw[known[-1]], 0))
    return out


MIN_UNSEEN_SHIFT = 20  # s; an unseen shift inserted into a bench-to-bench gap is at least this long
EVENT_TOL = 1.5  # s; a switch at second k is explained by an anonymous crossing within this of k
NO_EVIDENCE = 200.0  # cost of a switch no crossing explains (in count-error seconds, see _count_cost)
OVER_WEIGHT = 1.0  # >1 penalises 6 on the ice more than 4 (tried 4 with NO_EVIDENCE 25: placements drifted)


def _count_cost(c, skaters):
    d = c - skaters
    return np.where(d > 0, OVER_WEIGHT, 1.0) * d ** 2
SHARED = 100.0  # cost per other switch already explained by the same crossing


def _evidence(ev, n):
    """Per switch position k (0..n): index of the nearest crossing within EVENT_TOL, or -1."""
    out = np.full(n + 1, -1)
    if len(ev) == 0:
        return out
    k = np.arange(n + 1)
    j = np.clip(np.searchsorted(ev, k), 1, len(ev) - 1) if len(ev) > 1 else np.zeros(n + 1, int)
    if len(ev) > 1:
        j = np.where(np.abs(ev[j - 1] - k) <= np.abs(ev[j] - k), j - 1, j)
    out[np.abs(ev[j] - k) <= EVENT_TOL] = j[np.abs(ev[j] - k) <= EVENT_TOL]
    return out


def place_switches(raws, sts, skaters=5, passes=8, events=None):
    """Move each gap's switch to the second that keeps the team's on-ice count closest to `skaters`.

    raws/sts: lists of per-player arrays for one team (sts already filled at gap midpoints).
    events: {"on": seconds, "off": seconds} anonymous crossings of this team, relative to t0
    (st.crossings). With events, a switch must sit on a crossing of the right direction or pay
    NO_EVIDENCE, and crossings already used by another player's switch cost SHARED each. Keeping
    the last-seen state until the first sighting on the other side (the gap's last position) needs
    no crossing: it is the "stay put until seen" fallback.
    Coordinate descent: one gap at a time, everything else fixed."""
    sts = [s.copy() for s in sts]
    n = len(sts[0]) if sts else 0
    gl = [(i, g) for i, r in enumerate(raws) for g in gaps(r)]
    ev = {d: np.asarray(sorted((events or {}).get(d, [])), float) for d in ("on", "off")}
    evid = {d: _evidence(ev[d], n) for d in ev}
    use = {}  # gap index -> [(dir, event index)]

    def pen(d, ks, used, free=()):
        if events is None:
            return np.zeros(len(ks))
        e = evid[d][ks]
        p = np.where(e < 0, NO_EVIDENCE, SHARED * np.array([used.get((d, x), 0) for x in e]))
        for f in free:
            p[ks == f] = 0.0
        return p

    for _ in range(passes):
        moved = False
        for gi, (i, (a, b, left, right)) in enumerate(gl):
            count = sum((s == 1).astype(int) for s in sts) - (sts[i] == 1)
            cnt = count[a:b + 1]
            idx = np.arange(a, b + 1)
            used = {}
            for gj, lst in use.items():
                if gj != gi:
                    for u in lst:
                        used[u] = used.get(u, 0) + 1
            if left == right == 0:
                # bench on both sides: no shift, or one unseen shift [k1, k2) of at least MIN_UNSEEN_SHIFT
                new, mine = np.zeros(len(idx), int), []
                base = float(_count_cost(cnt, skaters).sum())
                best = base
                cs = np.concatenate([[0], np.cumsum(_count_cost(cnt + 1, skaters) - _count_cost(cnt, skaters))])
                ks = np.arange(a, b + 2)
                p_on, p_off = pen("on", ks, used), pen("off", ks, used)
                for k1 in range(len(idx)):
                    for k2 in range(k1 + MIN_UNSEEN_SHIFT, len(idx) + 1):
                        cost = base + cs[k2] - cs[k1] + p_on[k1] + p_off[k2]
                        if cost < best - 1e-9:
                            best = cost
                            new = ((idx >= a + k1) & (idx < a + k2)).astype(int)
                            mine = [("on", evid["on"][a + k1]), ("off", evid["off"][min(a + k2, n)])]
                use[gi] = [u for u in mine if u[1] >= 0]
                if not np.array_equal(new, sts[i][a:b + 1]):
                    sts[i][a:b + 1] = new
                    moved = True
                continue
            d = "off" if left == 1 else "on"
            ks = np.arange(a, b + 2)
            free = (b + 1,) + ((0,) if a == 0 else ())  # stay put until seen; leading gap: never on
            p = pen(d, ks, used, free)
            best, best_k = None, None
            for j, k in enumerate(ks):
                seg = np.where(idx < k, left, right)
                cost = float(_count_cost(cnt + (seg == 1), skaters).sum()) + p[j]
                if best is None or cost < best - 1e-9:
                    best, best_k = cost, k
            e = evid[d][min(best_k, n)]
            use[gi] = [(d, e)] if e >= 0 else []
            new = np.where(idx < best_k, left, right)
            if not np.array_equal(new, sts[i][a:b + 1]):
                sts[i][a:b + 1] = new
                moved = True
        if not moved:
            break
    return sts


def load_roster(spec):
    """Player keys from a truth.json (its players) or a comma list like "A#17,B#2"; None = any."""
    if not spec:
        return None
    if os.path.exists(spec):
        return set(json.load(open(spec))["players"])
    return {k.strip() for k in spec.split(",") if k.strip()}


def build(cache, labels_path, use_count=True, use_crossings=True, roster=None):
    tr = load_tracks(cache)
    meta = json.load(open(os.path.join(cache, "meta.json")))
    t0, t1 = meta["start"], meta["end"]
    labels = load_labels(labels_path)
    ps = meta.get("period_start", True)
    res = {}
    for (team, num), rows in sorted(number_rows(tr, labels).items()):
        if roster is not None and f"{team}#{num}" not in roster:
            continue  # a misread: not a number on this game's roster
        raw, cross = timeline(tr, rows, t0, t1)
        res[f"{team}#{num}"] = {"team": team, "number": num, "raw": raw, "state": fill(raw, ps),
                                "crossings": cross, "seen_s": int((raw >= 0).sum())}
    from .crossings import events as crossing_events, seen_on_ice
    ev = crossing_events(tr)
    if use_count:
        for team in {p["team"] for p in res.values()}:
            keys = [k for k, p in res.items() if p["team"] == team]
            tev = {d: [e[0] - t0 for e in ev[team][d]] for d in ("on", "off")} if use_crossings else None
            sts = place_switches([res[k]["raw"] for k in keys], [res[k]["state"] for k in keys], events=tev)
            for k, s in zip(keys, sts):
                res[k]["state"] = s
    for p in res.values():
        st = debounce(p["state"])
        p.update(raw=p["raw"].tolist(), state=st.tolist(), shifts=shifts(st, t0))
    icemask = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(cache))), "autotrack_cache", "icemask")
    return {"t0": t0, "t1": t1, "players": res, "crossings": ev,
            "seen_on_ice": seen_on_ice(tr, t0, t1, meta["fps"], icemask)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-count", action="store_true", help="midpoint switches, no 5-skater placement")
    ap.add_argument("--no-crossings", action="store_true", help="place switches by count only (old rule)")
    ap.add_argument("--roster", default=None, help="keep only these players: a truth.json (its players) "
                    "or a comma list like A#17,B#2; other reads are treated as misreads")
    args = ap.parse_args()
    labels = args.labels or default_labels(args.cache)
    out = args.out or os.path.join(args.cache, "ledger.json")
    led = build(args.cache, labels, use_count=not args.no_count, use_crossings=not args.no_crossings,
                roster=load_roster(args.roster))
    json.dump(led, open(out, "w"))
    for k, p in led["players"].items():
        sh = ", ".join(f"{a - led['t0']:.0f}-{b - led['t0']:.0f}" for a, b in p["shifts"])
        print(f"{k:6s} seen {p['seen_s']:3d}s  shifts: {sh}")


if __name__ == "__main__":
    main()
