"""Player-tracking spike: draw one tracker's tracks over the half-res region video.

  python -m pt.debugvid CACHE TRACKER OUT.mp4 [--start S --end S] [--tail 2]

Boxes are coloured by team (light blue = A, red = B, grey = other), labelled with the track id
and, where the bench spike's labels reach, the carried-over identity. Each track's feet trail
over the last --tail seconds shows its motion; a trail that jumps or changes colour is a swap.
"""

import argparse
import subprocess
import sys

import cv2
import numpy as np

from st.teams import classify
from .score import Cache, transfer_labels

COL = {"A": (235, 200, 80), "B": (60, 60, 230), "other": (160, 160, 160)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("tracker")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--tail", type=float, default=2.0)
    ap.add_argument("--labels", default=r"D:\RawVideo\2026-11-08\shift_cache\bench_930_1230")
    args = ap.parse_args()
    c = Cache(args.cache)
    tid = np.load(f"{args.cache}/tid_{args.tracker}.npy")
    ident = transfer_labels(c, args.labels)
    team = {}
    name = {}
    for k in np.unique(tid[tid >= 0]):
        r = tid == k
        team[k] = classify(np.median(c.hsv[r], axis=0))
        ids = [x for x in ident[r] if x]
        if ids:
            name[k] = max(set(ids), key=ids.count)
    fps, start = c.meta["fps"], c.meta["start"]
    s = args.start if args.start is not None else start
    e = args.end if args.end is not None else c.t.max()
    k0, k1 = int(round((s - start) * fps)), int(round((e - start) * fps))
    cap = cv2.VideoCapture(f"{args.cache}/region.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                            "-r", str(fps), "-i", "-", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "24", args.out],
                           stdin=subprocess.PIPE)
    order = np.argsort(c.frame, kind="stable")
    bounds = np.searchsorted(c.frame[order], np.arange(c.frame.max() + 2))
    tail = int(args.tail * fps)
    hist = {}
    for k in range(k0, min(k1, c.frame.max()) + 1):
        ok, img = cap.read()
        if not ok:
            break
        rows = order[bounds[k]:bounds[k + 1]]
        for i in rows:
            if tid[i] < 0:
                continue
            hist.setdefault(int(tid[i]), []).append((k, c.box[i]))
        for t_id, pts in hist.items():
            pts[:] = [p for p in pts if p[0] > k - tail]
            if len(pts) > 1:
                p = np.array([[(b[0] + b[2]) / 4, b[3] / 2] for _, b in pts], np.int32)
                cv2.polylines(img, [p], False, COL[team.get(t_id, "other")], 1)
        for i in rows:
            if tid[i] < 0:
                continue
            k_id = int(tid[i])
            b = (c.box[i] / 2).astype(int)
            col = COL[team.get(k_id, "other")]
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 1)
            lab = f"{k_id}" + (f" {name[k_id]}" if k_id in name else "")
            if ident[i]:
                lab += "*"
            cv2.putText(img, lab, (b[0], b[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{args.tracker}  t={start + k / fps:.1f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    enc.wait()


if __name__ == "__main__":
    sys.exit(main())
