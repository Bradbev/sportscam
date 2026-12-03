"""Debug video for the bench ledger (the "debug view on a switch" for the spike).

  python -m st.debugvid CACHE_DIR OUT.mp4 [--start S] [--end S] [--no-ledger]

Draws on the half-res strip proxy: every track box (colour = team, label = track id, number if
labelled, zone), the boards rail, and a panel listing each team's numbers on the ice and on the
bench according to the ledger at that second.
"""

import argparse
import json
import os
import subprocess

import cv2
import numpy as np

from .ledger import default_labels, load_labels, zone_of
from .teams import load_tracks

TEAM_COL = {"A": (235, 190, 60), "B": (200, 60, 200), "other": (150, 150, 150)}
SC = 0.5
PANEL_H = 170


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.cache, "meta.json")))
    tr = load_tracks(args.cache)
    lab_path = default_labels(args.cache)
    labels = load_labels(lab_path) if lab_path else {}
    led_path = os.path.join(args.cache, "ledger.json")
    led = json.load(open(led_path)) if (os.path.exists(led_path) and not args.no_ledger) else None
    zones = zone_of(tr, np.arange(len(tr.t)))

    def num_of(tid, t):
        for s in labels.get(int(tid), []):
            if s.get("from", -1e9) <= t <= s.get("to", 1e9):
                return s.get("number")
        return None

    cap = cv2.VideoCapture(os.path.join(args.cache, "strip.mp4"))
    W, H = int(cap.get(3)), int(cap.get(4))
    fps = meta["fps"]
    k0 = int(((args.start or meta["start"]) - meta["start"]) * fps)
    k1 = int(((args.end or meta["end"]) - meta["start"]) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{W}x{H + PANEL_H}", "-r", str(fps), "-i", "-", "-c:v", "h264_nvenc",
                            "-cq", "24", "-pix_fmt", "yuv420p", "-g", "10", args.out], stdin=subprocess.PIPE)
    by_frame = {}
    for i, f in enumerate(tr.frame):
        by_frame.setdefault(int(f), []).append(i)
    rx = np.arange(tr.strip[0], tr.strip[2] + 1, 50)
    rail = np.stack([(rx - tr.strip[0]) * SC, (tr.rail_y(rx) - tr.strip[1]) * SC], axis=1).astype(np.int32)
    for k in range(k0, k1):
        ok, img = cap.read()
        if not ok:
            break
        t = meta["start"] + k / fps
        cv2.polylines(img, [rail], False, (255, 0, 255), 2)
        for i in by_frame.get(k, []):
            tid = tr.tid[i]
            col = TEAM_COL[tr.team_of(tid)]
            x0, y0, x1, y1 = (tr.box[i] * SC).astype(int)
            n = num_of(tid, t)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 3 if n else 1)
            txt = f"{tid}" + (f" #{n}" if n else "") + {"bench": " B", "unknown": " ?"}.get(zones[i], "")
            cv2.putText(img, txt, (x0, y0 - 4), 0, 0.6, col, 2)
        panel = np.zeros((PANEL_H, W, 3), np.uint8)
        cv2.putText(panel, f"t={t:.1f}s  frame {k}", (10, 30), 0, 0.9, (255, 255, 255), 2)
        if led:
            s = int(t - led["t0"])
            for row, team in enumerate(["A", "B"]):
                on = sorted((p["number"] for p in led["players"].values()
                             if p["team"] == team and 0 <= s < len(p["state"]) and p["state"][s] == 1),
                            key=lambda x: int(x) if x.isdigit() else 999)
                off = sorted((p["number"] for p in led["players"].values()
                              if p["team"] == team and 0 <= s < len(p["state"]) and p["state"][s] == 0),
                             key=lambda x: int(x) if x.isdigit() else 999)
                y = 75 + 50 * row
                cv2.putText(panel, f"{team} on ice ({len(on)}): {' '.join(on)}", (10, y), 0, 0.9,
                            TEAM_COL[team], 2)
                cv2.putText(panel, f"bench: {' '.join(off)}", (W // 2, y), 0, 0.9, TEAM_COL[team], 2)
        enc.stdin.write(np.vstack([img, panel]).tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
