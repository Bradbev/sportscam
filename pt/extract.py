"""Player-tracking spike, pass 1: detect people on the whole ice + benches at the native frame rate.

  python -m pt.extract GAME_DIR START_S END_S [--model models/yolo11x.pt]

Detection only (no tracker), so several trackers can be run and compared offline on the same
boxes. Decodes every source frame (25 fps) of START_S..END_S (game-relative, across files),
warps the REGION of the base-rotation frame at full resolution and runs YOLO on it at full
resolution, like autotrack. Writes, under GAME_DIR/track_cache/dets_<start>_<end>/:

  dets.npz    one row per box: frame, t (s, game time), box (region coords), conf,
              torso colour (median H, S, V)
  region.mp4  the region at half resolution, every frame, for debug videos and appearance
  meta.json
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from af.calibration import load_calibration
from af.extract_dets import band_matrix, probe
from st.bench_extract import segments, torso_hsv

# Base-rotation frame: the far boards (autotrack band top) down past both benches (bench strip
# bottom). Full width.
REGION = (0, 1550, 4800, 3250)  # x0, y0, x1, y1


def reader(segs, w, h, fps, q):
    for path, a, b, k0 in segs:
        cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-ss", f"{a:.3f}", "-i", path,
               "-t", f"{b - a:.3f}", "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
        n = w * h * 3
        k = 0
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            q.put((k0 + k, np.frombuffer(buf, np.uint8).reshape(h, w, 3)))
            k += 1
        p.wait()
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("start", type=float)
    ap.add_argument("end", type=float)
    ap.add_argument("--model", default="models/yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.1)
    args = ap.parse_args()

    from ultralytics import YOLO
    vids = sorted(f for f in os.listdir(args.game) if f.upper().endswith(".MP4") and "_processed" not in f)
    w, h, fps, _ = probe(os.path.join(args.game, vids[0]))
    segs = segments([os.path.join(args.game, v) for v in vids], args.start, args.end, fps)
    if not segs:
        raise SystemExit("no video covers that time range")
    rot = load_calibration(args.game)[0]["rotation"]
    x0, y0, x1, y1 = REGION
    M, rot_w = band_matrix(w, h, rot, y0)
    x1 = min(x1, rot_w)
    rw, rh = x1 - x0, y1 - y0
    imgsz = int(np.ceil(rw / 32) * 32)

    out = os.path.join(args.game, "track_cache", f"dets_{int(args.start)}_{int(args.end)}")
    os.makedirs(out, exist_ok=True)
    json.dump({"segments": segs, "start": args.start, "end": args.end, "fps": fps, "region": [x0, y0, x1, y1],
               "rotation": rot, "imgsz": imgsz, "model": os.path.basename(args.model), "conf": args.conf},
              open(os.path.join(out, "meta.json"), "w"), indent=1)

    pw, ph = rw // 2 // 2 * 2, rh // 2 // 2 * 2
    proxy = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{pw}x{ph}",
        "-r", str(fps), "-i", "-", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21",
        os.path.join(out, "region.mp4")], stdin=subprocess.PIPE)

    q = queue.Queue(maxsize=8)
    threading.Thread(target=reader, args=(segs, w, h, fps, q), daemon=True).start()
    model = YOLO(args.model)
    rows = []
    t0 = time.time()
    n = 0
    while True:
        item = q.get()
        if item is None:
            break
        k, frame = item
        reg = cv2.warpAffine(frame, M, (rw, rh))
        res = model.predict(reg, imgsz=imgsz, classes=[0], conf=args.conf, verbose=False, quantize=16)[0]
        bx = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        cf = res.boxes.conf.cpu().numpy().astype(np.float32)
        t = args.start + k / fps
        for b, c in zip(bx, cf):
            rows.append((k, t, *b, c, *torso_hsv(reg, b)))
        proxy.stdin.write(cv2.resize(reg, (pw, ph), interpolation=cv2.INTER_AREA).tobytes())
        n += 1
        if n % 250 == 0:
            print(f"{n} frames ({n / fps:.0f}s) {n / (time.time() - t0):.1f} fps, {len(rows)} boxes", flush=True)
    proxy.stdin.close()
    proxy.wait()
    a = np.array(rows, np.float64) if rows else np.zeros((0, 10))
    np.savez_compressed(os.path.join(out, "dets.npz"), frame=a[:, 0].astype(np.int32), t=a[:, 1],
                        box=a[:, 2:6].astype(np.float32), conf=a[:, 6].astype(np.float32),
                        hsv=a[:, 7:10].astype(np.float32))
    print(f"done: {n} frames, {len(rows)} boxes, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
