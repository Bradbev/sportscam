"""Bench spike, pass 1: detect + track people on the near strip (benches, boards, near ice).

  python -m st.bench_extract GAME_DIR START_S END_S [--fps 10]

START_S/END_S are game-relative (seconds from the start of the first source file; the camera's
files are consecutive chunks). Decodes START_S..END_S at --fps across as many files as needed,
with one tracker throughout, warps the STRIP
region out of the base-rotation frame at full resolution, runs YOLO11x + ByteTrack on it and
writes, under GAME_DIR/shift_cache/bench_<start>_<end>/:

  tracks.npz   one row per (frame, person): t_ms, frame, tid, box (strip coords), conf,
               torso colour (median H, S, V)
  crops/       upper-body crops per track, every --crop-every frames: <tid>_<frame>.jpg
  strip.mp4    the strip at half resolution, for debug videos
"""

import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

from af.calibration import load_calibration
from af.extract_dets import band_matrix, probe
from .regions import game_strip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def frames(path, w, h, start, end, fps):
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-ss", f"{start:.3f}", "-i", path,
           "-t", f"{end - start:.3f}", "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
    n = w * h * 3
    k = 0
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield k, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        k += 1
    p.wait()


def torso_hsv(img, box):
    x0, y0, x1, y1 = box.astype(int)
    hh = y1 - y0
    ww = x1 - x0
    t = img[y0 + int(0.2 * hh):y0 + int(0.5 * hh), x0 + int(0.25 * ww):x1 - int(0.25 * ww)]
    if t.size == 0:
        return np.zeros(3, np.float32)
    hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return np.median(hsv, axis=0).astype(np.float32)


def segments(paths, start, end, fps):
    """(path, local_start, local_end, first_k) per file, on one frame grid start + k / fps."""
    out, off, k = [], 0.0, 0
    for p in paths:
        dur = probe_duration(p)
        t = start + k / fps  # next game time on the grid
        if t < off + dur and end > off:
            n = int(np.floor((min(end, off + dur) - t) * fps - 1e-6)) + 1
            if n > 0:
                out.append((p, t - off, t - off + n / fps, k))
                k += n
        off += dur
        if off >= end:
            break
    return out


def probe_duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", path]).decode().strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("start", type=float)
    ap.add_argument("end", type=float)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--crop-every", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=2560)
    args = ap.parse_args()

    from ultralytics import YOLO
    vids = sorted(f for f in os.listdir(args.game) if f.upper().endswith(".MP4") and "_processed" not in f)
    segs = segments([os.path.join(args.game, v) for v in vids], args.start, args.end, args.fps)
    if not segs:
        raise SystemExit("no video covers that time range")
    w, h, vfps, _ = probe(segs[0][0])
    rot = load_calibration(args.game)[0]["rotation"]
    M, _ = band_matrix(w, h, rot, 0)
    strip = game_strip(args.game)  # STRIP, moved with this game's boards rail
    x0, y0, x1, y1 = strip
    M = M.copy()
    M[0, 2] -= x0
    M[1, 2] -= y0
    sw, sh = x1 - x0, y1 - y0

    out = os.path.join(args.game, "shift_cache", f"bench_{int(args.start)}_{int(args.end)}")
    os.makedirs(os.path.join(out, "crops"), exist_ok=True)
    json.dump({"video": [sg[0] for sg in segs], "segments": segs, "start": args.start, "end": args.end, "fps": args.fps,
               "strip": list(strip), "rotation": rot}, open(os.path.join(out, "meta.json"), "w"), indent=1)

    proxy = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{sw // 2}x{sh // 2}",
        "-r", str(args.fps), "-i", "-", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23",
        os.path.join(out, "strip.mp4")], stdin=subprocess.PIPE)

    model = YOLO(os.path.join(ROOT, "models", "yolo11x.pt"))
    rows = []
    t0 = time.time()
    def all_frames():
        for p, a, b, k0 in segs:
            for k, frame in frames(p, w, h, a, b, args.fps):
                yield k0 + k, frame

    for k, frame in all_frames():
        strip = cv2.warpAffine(frame, M, (sw, sh))
        res = model.track(strip, persist=True, tracker="bytetrack.yaml", imgsz=args.imgsz, classes=[0],
                          conf=0.1, verbose=False, quantize=16)[0]
        t_ms = (args.start + k / args.fps) * 1000
        if res.boxes.id is not None:
            ids = res.boxes.id.cpu().numpy().astype(int)
            bx = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            cf = res.boxes.conf.cpu().numpy().astype(np.float32)
            for tid, b, c in zip(ids, bx, cf):
                rows.append((t_ms, k, tid, *b, c, *torso_hsv(strip, b)))
                if k % args.crop_every == 0 and b[3] - b[1] >= 60:
                    bx0, by0, bx1, by1 = b.astype(int)
                    cr = strip[max(by0, 0):by0 + int(0.65 * (by1 - by0)), max(bx0, 0):bx1]
                    if cr.size:
                        s = 160 / cr.shape[0]
                        if s < 1:
                            cr = cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                        cv2.imwrite(os.path.join(out, "crops", f"{tid}_{k}.jpg"), cr,
                                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        proxy.stdin.write(cv2.resize(strip, (sw // 2, sh // 2), interpolation=cv2.INTER_AREA).tobytes())
        if k % 100 == 0:
            print(f"{k} frames ({k / args.fps:.0f}s) {k / max(time.time() - t0, 1e-6):.1f} fps", flush=True)
    proxy.stdin.close()
    proxy.wait()
    a = np.array(rows, np.float32) if rows else np.zeros((0, 12), np.float32)
    np.savez_compressed(os.path.join(out, "tracks.npz"), t_ms=a[:, 0].astype(np.float64), frame=a[:, 1].astype(int),
                        tid=a[:, 2].astype(int), box=a[:, 3:7], conf=a[:, 7], hsv=a[:, 8:11])
    print(f"done: {len(rows)} rows, {len(np.unique(a[:, 2])) if len(a) else 0} tracks, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
