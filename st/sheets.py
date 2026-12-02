"""Contact sheets of track crops, for labelling and eyeballing.

  python -m st.sheets CACHE_DIR OUT_DIR [--per-track 12] [--tracks-per-sheet 12] [--min-crops 3]

One row per track: the track id, team guess, time span, then crops spread evenly over the track.
"""

import argparse
import glob
import os
import re
from collections import defaultdict

import cv2
import numpy as np

from .teams import load_tracks

H = 160


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("--per-track", type=int, default=12)
    ap.add_argument("--tracks-per-sheet", type=int, default=12)
    ap.add_argument("--min-crops", type=int, default=3)
    ap.add_argument("--team", default=None, help="only this team (A, B, ref, other)")
    ap.add_argument("--ids", default=None, help="file of whitespace-separated track ids to include")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tr = load_tracks(args.cache)
    crops = defaultdict(list)
    for f in glob.glob(os.path.join(args.cache, "crops", "*.jpg")):
        m = re.match(r"(\d+)_(\d+)\.jpg", os.path.basename(f))
        crops[int(m.group(1))].append((int(m.group(2)), f))
    only = set(int(x) for x in open(args.ids).read().split()) if args.ids else None
    tids = sorted(t for t in crops if len(crops[t]) >= args.min_crops
                  and (args.team is None or tr.team_of(t) == args.team)
                  and (only is None or t in only))
    rows = []
    for tid in tids:
        cs = sorted(crops[tid])
        pick = np.linspace(0, len(cs) - 1, min(args.per_track, len(cs))).round().astype(int)
        imgs = []
        for i in pick:
            im = cv2.imread(cs[i][1])
            im = cv2.resize(im, (max(1, int(im.shape[1] * H / im.shape[0])), H))
            cv2.putText(im, str(cs[i][0]), (2, H - 4), 0, 0.45, (0, 255, 255), 1)
            imgs.append(im)
        lo, hi = tr.span(tid)
        label = np.zeros((H, 170, 3), np.uint8)
        for j, s in enumerate([f"id {tid}", f"team {tr.team_of(tid)}", f"{lo:.0f}-{hi:.0f}s",
                               f"n={len(cs)}"]):
            cv2.putText(label, s, (4, 28 + 34 * j), 0, 0.75, (255, 255, 255), 2)
        rows.append(np.hstack([label] + imgs))
    for s in range(0, len(rows), args.tracks_per_sheet):
        chunk = rows[s:s + args.tracks_per_sheet]
        W = max(r.shape[1] for r in chunk)
        sheet = np.vstack([np.pad(r, ((0, 4), (0, W - r.shape[1]), (0, 0))) for r in chunk])
        cv2.imwrite(os.path.join(args.out, f"sheet_{s // args.tracks_per_sheet:03d}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{len(rows)} tracks -> {args.out}")


if __name__ == "__main__":
    main()
