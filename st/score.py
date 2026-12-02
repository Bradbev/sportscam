"""Score ledgers against the manual truth from st.validate.

  python -m st.score CACHE_DIR LEDGER.json [LEDGER2.json ...] [--all] [--window 10]

Only players marked done in truth.json are scored (--all: every player in it).
  seconds  per-player-second on/off agreement (a player missing from the ledger counts as off)
  edges    true crossings (shift starts/ends, not the clip bounds) matched one-to-one to predicted
           crossings of the same kind within --window s: matched, missed, extra, median |error|
Players the ledger has but the truth doesn't (misread numbers) are listed with their on-ice time.
Also, for every edge confirmed in the page (any player, done or not): the error to the nearest
predicted edge of the same player and kind.
"""

import argparse
import json
import os

import numpy as np


def states(shifts, t0, t1):
    n = int(round(t1 - t0))
    tc = t0 + np.arange(n) + 0.5
    st = np.zeros(n, int)
    for a, b in shifts:
        st[(tc >= a) & (tc < b)] = 1
    return st


def edges(shifts, t0, t1):
    out = []
    for a, b in shifts:
        if a > t0 + 0.05:
            out.append(("on", a))
        if b < t1 - 0.05:
            out.append(("off", b))
    return out


def match(true_e, pred_e, window):
    pairs = sorted((abs(t - p), i, j) for i, (k, t) in enumerate(true_e) for j, (kp, p) in enumerate(pred_e)
                   if k == kp and abs(t - p) <= window)
    ti, pj, errs = set(), set(), []
    for d, i, j in pairs:
        if i not in ti and j not in pj:
            ti.add(i)
            pj.add(j)
            errs.append(d)
    return len(errs), len(true_e) - len(errs), len(pred_e) - len(errs), errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("ledgers", nargs="+")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--window", type=float, default=10.0)
    args = ap.parse_args()
    truth = json.load(open(os.path.join(args.cache, "truth.json")))
    t0, t1 = truth["t0"], truth["t1"]
    tp = {k: p for k, p in truth["players"].items() if args.all or p.get("done")}
    confirmed = [(k, e, s[e]) for k, p in truth["players"].items() for s in p["shifts"]
                 for e in ("on", "off") if s[e + "_ok"] and t0 + 0.05 < s[e] < t1 - 0.05]
    unverified = sum(not s[f] for p in tp.values() for s in p["shifts"] for f, e in (("on_ok", "on"), ("off_ok", "off"))
                     if t0 + 0.05 < s[e] < t1 - 0.05)
    print(f"truth: {len(tp)} players done, {unverified} unverified edges among them; "
          f"{len(confirmed)} confirmed edges in all")
    for path in args.ledgers:
        led = json.load(open(path if os.path.exists(path) else os.path.join(args.cache, path)))
        pp = {k: p["shifts"] for k, p in led["players"].items()}
        agree = total = 0
        m_all = miss_all = extra_all = 0
        errs_all = []
        rows = []
        for k, p in sorted(tp.items()):
            ts = [(s["on"], s["off"]) for s in p["shifts"]]
            ps = pp.get(k, [])
            a = states(ts, t0, t1)
            b = states(ps, t0, t1)
            agree += int((a == b).sum())
            total += len(a)
            m, miss, extra, errs = match(edges(ts, t0, t1), edges(ps, t0, t1), args.window)
            m_all, miss_all, extra_all = m_all + m, miss_all + miss, extra_all + extra
            errs_all += errs
            rows.append(f"  {k:6s} seconds {(a == b).mean():.2f}  edges {m} matched, {miss} missed, {extra} extra"
                        + ("" if k in pp else "  (not in ledger)"))
        print(f"\n{os.path.basename(path)}")
        if confirmed:
            errs = []
            for k, e, t in confirmed:
                pe = [x for kind, x in edges(pp.get(k, []), t0, t1) if kind == e]
                errs.append(min((abs(x - t) for x in pe), default=float("inf")))
            errs = np.array(errs)
            print(f"  confirmed edges: {(errs <= 2).sum()}/{len(errs)} within 2 s, {(errs <= 5).sum()} within 5 s, "
                  f"{(errs <= 10).sum()} within 10 s; median error {np.median(errs):.1f} s")
        if not tp:
            continue
        print(f"  seconds agreement {agree / total:.3f}  ({agree}/{total} player-seconds)")
        med = f"{np.median(errs_all):.1f}" if errs_all else "-"
        print(f"  edges: {m_all} matched (median |error| {med} s), {miss_all} missed, {extra_all} extra"
              f"  [window {args.window:g} s]")
        print("\n".join(rows))
        spurious = {k: int(states(s, t0, t1).sum()) for k, s in pp.items() if k not in truth["players"]}
        if spurious:
            print("  not in truth (misreads?): " + ", ".join(f"{k} on {v}s" for k, v in sorted(spurious.items())))


if __name__ == "__main__":
    main()
