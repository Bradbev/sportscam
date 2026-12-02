"""Score the number reader against the by-eye labels.

  python -m st.eval_reader CACHE_DIR [--mode pad|stretch] [--teams A,B]

Every saved crop inside a labelled track segment is read. Many of those crops show no number
(front views, turned, hidden), so the reader *should* abstain on them; recall is therefore
reported per labelled segment ("did it get at least one confident correct read") and per crop
as an upper-bound-free share. Precision is the share of confident digit reads that match the
label. Reads of the wrong team's numbers count as wrong.
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import cv2
import numpy as np

from .ledger import load_labels
from .reader import read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--mode", default="pad")
    ap.add_argument("--save", default=None, help="write per-crop reads to this json")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.cache, "meta.json")))
    labels = load_labels(os.path.join(args.cache, "labels.json"))

    items = []  # (tid, k, seg_index, number, path)
    for f in glob.glob(os.path.join(args.cache, "crops", "*.jpg")):
        tid, k = map(int, re.match(r"(\d+)_(\d+)\.jpg", os.path.basename(f)).groups())
        if tid not in labels:
            continue
        t = meta["start"] + k / meta["fps"]
        for si, s in enumerate(labels[tid]):
            if s.get("from", -1e9) <= t <= s.get("to", 1e9):
                items.append((tid, k, si, s["number"], f))
                break
    crops = [cv2.imread(it[4]) for it in items]
    reads = read(crops, args.mode)
    if args.save:
        json.dump([{"tid": it[0], "k": it[1], "label": it[3], "text": r[0], "conf": r[1]}
                   for it, r in zip(items, reads)], open(args.save, "w"))

    conf = np.array([r[1] for r in reads])
    num = [r[2] for r in reads]
    lab = [it[3] for it in items]
    is_digit = np.array([n is not None for n in num])
    correct = np.array([n == l for n, l in zip(num, lab)])
    segs = defaultdict(list)
    for i, it in enumerate(items):
        segs[(it[0], it[2])].append(i)
    print(f"{len(items)} labelled crops in {len(segs)} labelled track segments (mode={args.mode})")
    print(f"{'thresh':>6} {'reads':>6} {'precision':>9} {'crop share':>10} {'segs w/ correct':>15} "
          f"{'segs w/ wrong':>13} {'seg vote ok':>11}")
    for th in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
        acc = is_digit & (conf >= th)
        n = acc.sum()
        prec = correct[acc].mean() if n else float("nan")
        sc = sw = sv = 0
        for idx in segs.values():
            idx = np.array(idx)
            a = idx[acc[idx]]
            if len(a) == 0:
                continue
            sc += correct[a].any()
            sw += (~correct[a]).any()
            votes = defaultdict(float)
            for i in a:
                votes[num[i]] += conf[i]
            sv += max(votes, key=votes.get) == lab[idx[0]]
        print(f"{th:6.2f} {n:6d} {prec:9.3f} {n / len(items):10.3f} {sc:8d}/{len(segs):<6d} {sw:13d} "
              f"{sv:11d}")
    wrong = defaultdict(int)
    for i in np.nonzero(is_digit & (conf >= 0.9) & ~correct)[0]:
        wrong[(lab[i], num[i])] += 1
    print("most common confident (>=0.9) errors, label->read:",
          sorted(wrong.items(), key=lambda x: -x[1])[:12])


if __name__ == "__main__":
    main()
