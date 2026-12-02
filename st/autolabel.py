"""Labels from the number reader instead of by eye.

  python -m st.autolabel CACHE_DIR [--thresh 0.95] [--out autolabels.json]

Reads every saved crop with several torso windows and squash settings, keeps the most
confident digit read per crop, and turns confident reads into track labels:
  * reads of a track are grouped into runs of the same number (an id switch shows up as a
    change of number along the track);
  * each run labels the track from halfway to the previous run to halfway to the next one;
  * the track's team comes from its colour.

Roster discovery (which numbers exist for a team) is strict, and bench reads count for more:
  * a number joins the roster if it is read on the bench on >= MIN_BENCH_TRACKS different
    tracks, or anywhere on >= MIN_ANY_TRACKS different tracks;
  * a number that is a substring of a much more frequent one (7 inside 17/27, 1 inside 11/41)
    is dropped unless it was itself read on the bench on several tracks;
  * reads of numbers outside the roster are ignored. Ice reads only ever confirm known numbers.
  * optionally (--min-read-h), reads from small far-ice boxes are ignored altogether.
"""

import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

import cv2
import numpy as np

from .ledger import zone_of
from . import reader
from .reader import read
from .teams import classify, load_tracks

MIN_BENCH_TRACKS = 2
MIN_ANY_TRACKS = 3
SUBSTRING_RATIO = 3.0
MIN_READ_H = 0  # px; 150 drops far-ice reads (mostly misreads) but cost agreement on 2026-11-08

VARIANTS = [((0.1, 0.6, 0.05, 0.95), "stretch"), ((0.15, 0.7, 0.05, 0.95), "stretch"),
            ((0.2, 0.75, 0.05, 0.95), "stretch"), ((0.25, 0.85, 0.1, 0.9), "stretch"),
            ((0.25, 0.85, 0.1, 0.9), "half"), ((0.2, 0.75, 0.05, 0.95), "half")]


def read_all(cache):
    """{(tid, k): (number, conf)} best digit read per crop over VARIANTS (cached in reads.json)."""
    tag = os.path.splitext(os.path.basename(reader.WEIGHTS))[0] if (reader.WEIGHTS and os.path.exists(reader.WEIGHTS))         else "stock"
    path = os.path.join(cache, f"reads_{tag}.json")
    if os.path.exists(path):
        return {tuple(map(int, k.split("_"))): tuple(v) for k, v in json.load(open(path)).items()}
    keys, crops = [], []
    for f in glob.glob(os.path.join(cache, "crops", "*.jpg")):
        keys.append(tuple(map(int, re.match(r"(\d+)_(\d+)\.jpg", os.path.basename(f)).groups())))
        crops.append(cv2.imread(f))
    best = {k: (None, 0.0) for k in keys}
    for win, mode in VARIANTS:
        for k, (_, conf, num) in zip(keys, read(crops, mode, window=win)):
            if num is not None and conf > best[k][1]:
                best[k] = (num, conf)
    json.dump({f"{a}_{b}": v for (a, b), v in best.items()}, open(path, "w"))
    return best


def discover_roster(tr, conf_reads):
    """team -> set of numbers, from confident reads (see module doc)."""
    bench_tracks, any_tracks, reads = defaultdict(set), defaultdict(set), Counter()
    for (tid, team), rs in conf_reads.items():
        for _, n, z in rs:
            any_tracks[(team, n)].add(tid)
            reads[(team, n)] += 1
            if z == "bench":
                bench_tracks[(team, n)].add(tid)
    roster = defaultdict(set)
    for (team, n), tids in any_tracks.items():
        if len(bench_tracks[(team, n)]) >= MIN_BENCH_TRACKS or len(tids) >= MIN_ANY_TRACKS:
            roster[team].add(n)
    for team in list(roster):
        for n in list(roster[team]):
            longer = [m for m in roster[team] if m != n and n in m]
            if any(reads[(team, m)] >= SUBSTRING_RATIO * reads[(team, n)] for m in longer) \
                    and len(bench_tracks[(team, n)]) < 2 * MIN_BENCH_TRACKS:
                roster[team].discard(n)
    return roster


def build(cache, thresh, min_h=MIN_READ_H):
    meta = json.load(open(os.path.join(cache, "meta.json")))
    tr = load_tracks(cache)
    reads = read_all(cache)
    zone = {}
    for i, (tid, k) in enumerate(zip(tr.tid, tr.frame)):
        zone[(int(tid), int(k))] = i
    zones = zone_of(tr, np.arange(len(tr.t)))
    conf_reads = defaultdict(list)  # (tid, team) -> reads; team from the crop's own colour
    for (tid, k), (num, conf) in reads.items():
        if num is None or conf < thresh or (tid, k) not in zone:
            continue
        i = zone[(tid, k)]
        if tr.box[i, 3] - tr.box[i, 1] < min_h:
            continue
        team = classify(tr.hsv[i])
        if team in ("A", "B"):
            conf_reads[(tid, team)].append((k, num, zones[i]))
    roster = discover_roster(tr, conf_reads)
    per_track = defaultdict(list)
    for (tid, team), rs in conf_reads.items():
        per_track[tid] += [(k, (team, n)) for k, n, _ in rs if n in roster[team]]
    labels = {}
    for tid, rs in per_track.items():
        rs.sort()
        if not rs:
            continue
        runs = []  # [(team, number), first_k, last_k]
        for k, tn in rs:
            if runs and runs[-1][0] == tn:
                runs[-1][2] = k
            else:
                runs.append([tn, k, k])
        segs = []
        for i, ((team, n), a, b) in enumerate(runs):
            seg = {"team": team, "number": n}
            if i > 0:
                seg["from"] = meta["start"] + 0.5 * (runs[i - 1][2] + a) / meta["fps"]
            if i < len(runs) - 1:
                seg["to"] = meta["start"] + 0.5 * (b + runs[i + 1][1]) / meta["fps"]
            segs.append(seg)
        labels[str(tid)] = segs
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--thresh", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-read-h", type=float, default=MIN_READ_H)
    args = ap.parse_args()
    labels = build(args.cache, args.thresh, args.min_read_h)
    out = args.out or os.path.join(args.cache, "autolabels.json")
    json.dump(labels, open(out, "w"), indent=0)
    nums = Counter((s["team"], s["number"]) for v in labels.values() for s in v)
    print(f"{len(labels)} tracks labelled; numbers found: "
          f"{sorted(nums.items(), key=lambda x: (x[0][0], int(x[0][1])))}")


if __name__ == "__main__":
    main()
