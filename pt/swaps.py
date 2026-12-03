"""Player-tracking spike: fix same-team swaps with appearance, at contacts.

  python -m pt.swaps CACHE TRACKER [--mode fix|cut|both] [--margin 0.03] [--window 1.5]

A tracker swaps teammates when their boxes overlap: a check, a board battle, a crowded bench.
Jersey colour can't see it (pt.split). This uses a generic appearance embedding per box
(pt.embed, DINOv2 ViT-S, frozen):

  contacts   episodes where two tracked boxes of the same team (pt.split.box_class, A or B)
             overlap (IoU >= --iou), merged over gaps of up to 3 frames
  decide     for each episode, in time order: each track's mean embedding from the nearest
             "clean" boxes (overlapping no other box by more than CLEAN_IOU), up to --window s
             worth, within LOOK_S s before and after the episode.
             straight = sim(p_before, p_after) + sim(q_before, q_after); crossed likewise.
               ends       a track starts or ends in the contact: not a swap of two tracks
               undecided  fewer than min_clean clean boxes on some side
               swap       crossed > straight + margin
               keep       otherwise
  modes      fix:  on "swap", exchange the two tracks' tails from the middle of the episode
             cut:  on "swap" or "undecided", cut both tracks there, so the joining step decides
             both: exchange on "swap", cut on "undecided"

Writes CACHE/tid_<TRACKER>_sw<mode>.npy, and CACHE/swaps_<TRACKER>.json (every episode with
its scores and decision, and with --labels its truth from carried-over numbers) for checking.
"""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

from st.regions import game_of_cache

from .split import box_class

CLEAN_IOU = 0.1  # a box is "clean" (its embedding is its own) if it overlaps no other box more than this
LOOK_S = 5.0  # how far from a contact to look for clean boxes
LABELS = os.path.join("D:" + os.sep, "RawVideo", "2026-11-08", "shift_cache", "bench_930_1230")


def iou_matrix(b):
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area[:, None] + area[None, :] - inter + 1e-6)


def contacts(frame, box, tid, cls, iou_min, gap=3):
    """Same-team overlapping track pairs -> list of (row a, row b, first frame, last frame), where
    rows a and b are one overlapping pair of boxes in the episode's last frame (so the current
    track ids can be read from them after earlier fixes); plus a per-row 'clean' flag (the box
    overlaps no other box by more than CLEAN_IOU)."""
    order = np.argsort(frame, kind="stable")
    bounds = np.searchsorted(frame[order], np.arange(frame.max() + 2))
    clean = np.ones(len(frame), bool)
    eps = {}
    out = []
    for k in range(frame.max() + 1):
        rows = order[bounds[k]:bounds[k + 1]]
        if len(rows) < 2:
            continue
        m = iou_matrix(box[rows])
        np.fill_diagonal(m, 0)
        clean[rows[(m > CLEAN_IOU).any(axis=1)]] = False
        ii, jj = np.nonzero(np.triu(m >= iou_min))
        for a, b in zip(rows[ii], rows[jj]):
            p, q = int(tid[a]), int(tid[b])
            if p < 0 or q < 0 or p == q or cls[a] != cls[b] or cls[a] not in "AB":
                continue
            key = (min(p, q), max(p, q))
            e = eps.get(key)
            if e and k - e[1] <= gap:
                e[1], e[2], e[3] = k, a, b
            else:
                if e:
                    out.append((e[2], e[3], e[0], e[1]))
                eps[key] = [k, k, a, b]
    out += [(e[2], e[3], e[0], e[1]) for e in eps.values()]
    out.sort(key=lambda x: x[2])
    return out, clean


def mean_emb(rows, emb):
    if len(rows) == 0:
        return None
    v = emb[rows].astype(np.float32).mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def run(cache, tracker, mode="fix", margin=0.03, window=1.5, iou_min=0.3, min_clean=5, ident=None):
    """ident (optional): carried-over identity per row (pt.score.transfer_labels); when given,
    each episode records "truth": swap / same / other / unknown from the numbers on both sides."""
    d = np.load(os.path.join(cache, "dets.npz"))
    frame, t, box = d["frame"], d["t"], d["box"]
    emb = np.load(os.path.join(cache, "emb.npy"))
    has_emb = np.abs(emb).sum(axis=1) > 0
    cls = box_class(d["hsv"], game_of_cache(cache))
    tid = np.load(os.path.join(cache, f"tid_{tracker}.npy")).copy()
    eps, clean = contacts(frame, box, tid, cls, iou_min)
    fps = 25.0
    nw, look = int(window * fps), LOOK_S * fps
    nxt = int(tid.max()) + 1
    log = []
    for a, b, f0, f1 in eps:
        p, q = int(tid[a]), int(tid[b])  # current ids: earlier fixes may have renamed them
        if p == q or p < 0 or q < 0:
            continue
        mid = 0.5 * (f0 + f1)
        rp = np.nonzero(tid == p)[0]
        rq = np.nonzero(tid == q)[0]

        def side(r, before):
            """The nearest clean boxes (up to `window` s worth) within LOOK_S s of the episode."""
            if before:
                r = r[(frame[r] < f0) & (frame[r] >= f0 - look) & clean[r] & has_emb[r]]
                return r[np.argsort(frame[r])][-nw:]
            r = r[(frame[r] > f1) & (frame[r] <= f1 + look) & clean[r] & has_emb[r]]
            return r[np.argsort(frame[r])][:nw]

        def cut_both():
            nonlocal nxt
            for x in (p, q):
                tail = (tid == x) & (frame > mid)
                if tail.any() and ((tid == x) & (frame <= mid)).any():
                    tid[tail] = nxt
                    nxt += 1

        pb, pa, qb, qa = side(rp, True), side(rp, False), side(rq, True), side(rq, False)
        rec = {"p": p, "q": q, "f0": int(f0), "f1": int(f1), "t0": float(t[a] - (f1 - f0) / fps),
               "t1": float(t[a]), "n": [len(pb), len(pa), len(qb), len(qa)],
               "foot": [float(0.5 * (box[a, 0] + box[a, 2])), float(box[a, 3])]}  # region coords
        if ident is not None:
            def lab(r, before):
                r = r[(frame[r] < f0) & (frame[r] >= f0 - look)] if before else \
                    r[(frame[r] > f1) & (frame[r] <= f1 + look)]
                v = [x for x in ident[r] if x]
                return max(set(v), key=v.count) if v else ""
            lp = (lab(rp, True), lab(rp, False))
            lq = (lab(rq, True), lab(rq, False))
            rec["labels"] = [lp, lq]
            # A swap is one track carrying two different numbers across the contact. A track that
            # ends while another starts on the same player is a hand-off (a break), not a swap.
            own = [lp[0] == lp[1] for lp_ in (lp, lq) for lp in [lp_] if lp[0] and lp[1]]
            if own and not all(own):
                rec["truth"] = "swap"
            elif own:
                rec["truth"] = "same"
            else:
                rec["truth"] = "unknown"
        # Which sides exist: a track may start or end in the contact. With both before and both
        # after it's a 2x2 match; with one missing it's 1 against 2 (did the track that carries on
        # pick up the other player?). With one on each side there's nothing to decide.
        bef = [x for x, r in ((p, rp), (q, rq)) if (frame[r] < f0).any()]
        aft = [x for x, r in ((p, rp), (q, rq)) if (frame[r] > f1).any()]
        rec["kind"] = f"{len(bef)}x{len(aft)}"
        emb_b = {p: pb, q: qb}
        emb_a = {p: pa, q: qa}
        if len(bef) + len(aft) < 3:
            rec["decision"] = "ends"
        elif min(len(emb_b[x]) for x in bef) < min_clean or min(len(emb_a[x]) for x in aft) < min_clean:
            rec["decision"] = "undecided"
            if mode in ("cut", "both"):
                cut_both()
        else:
            B = {x: mean_emb(emb_b[x], emb) for x in bef}
            A = {x: mean_emb(emb_a[x], emb) for x in aft}
            o = {p: q, q: p}
            straight = sum(float(B[x] @ A[x]) for x in bef if x in A)
            if len(bef) == 2 and len(aft) == 2:
                crossed = sum(float(B[x] @ A[o[x]]) for x in bef)
            elif len(bef) == 1:  # one track came in, two go out: which one is it?
                x = bef[0]
                crossed = float(B[x] @ A[o[x]])
            else:  # two came in, one goes out: whose player is it?
                x = aft[0]
                crossed = float(B[o[x]] @ A[x])
            rec.update(straight=straight, crossed=crossed)
            rec["decision"] = "swap" if crossed > straight + margin else "keep"
            if rec["decision"] == "swap":
                if mode == "cut":
                    cut_both()
                else:  # exchange the tails (a missing tail exchanges as nothing)
                    tp = (tid == p) & (frame > mid)
                    tq = (tid == q) & (frame > mid)
                    tid[tp] = q
                    tid[tq] = p
        log.append(rec)
    suffix = {"fix": "swfix", "cut": "swcut", "both": "swboth"}[mode]
    np.save(os.path.join(cache, f"tid_{tracker}_{suffix}.npy"), tid)
    json.dump(log, open(os.path.join(cache, f"swaps_{tracker}_{suffix}.json"), "w"), indent=0)
    n = Counter(r["decision"] for r in log)
    print(f"{tracker} {mode}: {len(log)} contacts: {dict(n)}")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("tracker")
    ap.add_argument("--mode", default="fix", choices=["fix", "cut", "both"])
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--window", type=float, default=1.5)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--labels", default=LABELS,
                    help="bench-spike cache whose labels give each contact a truth ('' to skip)")
    args = ap.parse_args()
    ident = None
    if args.labels:
        from .score import Cache, transfer_labels
        ident = transfer_labels(Cache(args.cache), args.labels)
    log = run(args.cache, args.tracker, args.mode, args.margin, args.window, args.iou, ident=ident)
    if ident is not None:
        cm = Counter((r["truth"], r["decision"]) for r in log if r.get("truth", "unknown") != "unknown")
        print("contacts with numbers on both tracks, both sides (truth -> decision):")
        for (tr, de), n in sorted(cm.items()):
            print(f"  {tr:>6} -> {de:<10} {n}")


if __name__ == "__main__":
    sys.exit(main())
