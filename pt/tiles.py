"""Player-tracking spike: tiled detection against full-resolution detection, on sampled frames.

  python -m pt.tiles GAME_DIR START_S END_S [--every 2] [--model ...]

Takes one frame every --every s of START_S..END_S, warps the region like pt.extract, and runs:
  full      the whole region at imgsz 4800 (what pt.extract does): the reference
  tiles     1280 px tiles at imgsz 1280 (5 x 2 over the 4799 x 1700 region, >= 256 px overlap),
            one batch; each box is kept by the tile whose core (the tile minus half the overlap
            on each inner side) holds its centre
  downN     the whole region scaled to imgsz N (1920, 2560, 3200): one cheaper pass
Tiles cover ~2x the region's pixels (two rows of 1280 overlap by ~860 px to cover 1700), so they
can't be cheaper than the full pass; scaling down is the speed option.
Recall = share of the reference boxes (conf >= --ref-conf) matched by a variant's box (IoU >= 0.5,
any conf >= 0.1), by box height and zone; "extra" = a variant's boxes with conf >= --ref-conf
that match no reference box. Times are GPU inference only (synchronised), per frame.
Writes GAME_DIR/track_cache/tiles_<start>_<end>.json.
"""

import argparse
import json
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from af.calibration import load_calibration
from af.extract_dets import band_matrix, probe
from st.bench_extract import segments
from st.regions import rail_from_edges

from .extract import REGION, reader

TILE, MIN_OVERLAP = 1280, 256
H_BINS = [(0, 60), (60, 100), (100, 200), (200, 9999)]


def tile_grid(n, tile=TILE, min_overlap=MIN_OVERLAP):
    """Tile starts along one axis of length n, and each tile's core [c0, c1)."""
    if n <= tile:
        return [0], [(0, n)]
    k = int(np.ceil((n - min_overlap) / (tile - min_overlap)))
    starts = np.round(np.linspace(0, n - tile, k)).astype(int).tolist()
    cores = []
    for i, s in enumerate(starts):
        c0 = 0 if i == 0 else (starts[i - 1] + tile + s) // 2
        c1 = n if i == k - 1 else (s + tile + starts[i + 1]) // 2
        cores.append((c0, c1))
    return starts, cores


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-6)


def match(ref, det, thr=0.5):
    """Boolean matched flags for ref rows and det rows (one-to-one, IoU >= thr)."""
    mr, md = np.zeros(len(ref), bool), np.zeros(len(det), bool)
    if len(ref) and len(det):
        m = iou(ref, det)
        r, c = linear_sum_assignment(-m)
        ok = m[r, c] >= thr
        mr[r[ok]] = True
        md[c[ok]] = True
    return mr, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("start", type=float)
    ap.add_argument("end", type=float)
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--model", default="C:/dev/sportscam/models/yolo11x.pt")
    ap.add_argument("--ref-conf", type=float, default=0.3)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO
    vids = sorted(f for f in os.listdir(args.game) if f.upper().endswith(".MP4") and "_processed" not in f)
    w, h, fps, _ = probe(os.path.join(args.game, vids[0]))
    segs = segments([os.path.join(args.game, v) for v in vids], args.start, args.end, fps)
    rot = load_calibration(args.game)[0]["rotation"]
    x0, y0, x1, y1 = REGION
    M, rot_w = band_matrix(w, h, rot, y0)
    x1 = min(x1, rot_w)
    rw, rh = x1 - x0, y1 - y0
    xs, xcores = tile_grid(rw)
    ys, ycores = tile_grid(rh)
    print(f"region {rw}x{rh}: {len(xs)} x {len(ys)} tiles of {TILE}")
    e = np.load(os.path.join(args.game, "autotrack_cache", "icemask", "ice_edges.npz"))

    model = YOLO(args.model)
    kw = dict(classes=[0], conf=0.1, verbose=False, quantize=16)  # FP16, as pt.extract

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - t

    def boxes(res):
        return res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()

    def run_full(reg):
        return boxes(model.predict(reg, imgsz=int(np.ceil(rw / 32) * 32), **kw)[0])

    def run_down(size):
        return lambda reg: boxes(model.predict(reg, imgsz=size, **kw)[0])

    def run_tiles(reg):
        crops, offs = [], []
        for ty, (cy0, cy1) in zip(ys, ycores):
            for tx, (cx0, cx1) in zip(xs, xcores):
                crops.append(reg[ty:ty + TILE, tx:tx + TILE])
                offs.append((tx, ty, cx0, cx1, cy0, cy1))
        bb, cc = [], []
        for res, (tx, ty, cx0, cx1, cy0, cy1) in zip(model.predict(crops, imgsz=TILE, **kw), offs):
            b, c = boxes(res)
            b = b + [tx, ty, tx, ty]
            mx, my = 0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])
            keep = (mx >= cx0) & (mx < cx1) & (my >= cy0) & (my < cy1)
            bb.append(b[keep])
            cc.append(c[keep])
        return np.concatenate(bb), np.concatenate(cc)

    variants = {"tiles": run_tiles, **{f"down{z}": run_down(z) for z in (1920, 2560, 3200)}}
    q = queue.Queue(maxsize=4)
    threading.Thread(target=reader, args=(segs, w, h, 1.0 / args.every, q), daemon=True).start()
    rec = {"heights": [], "zones": [], "found": {v: [] for v in variants}, "extra": {v: 0 for v in variants},
           "time": {v: [] for v in ["full", *variants]}, "n_ref": 0}
    n = 0
    while True:
        item = q.get()
        if item is None:
            break
        _, frame = item
        reg = cv2.warpAffine(frame, M, (rw, rh))
        if n == 0:  # warm-up: cudnn autotune and allocations for each input size
            run_full(reg), [fn(reg) for fn in variants.values()]
        (rb, rc), dt = timed(lambda: run_full(reg))
        rec["time"]["full"].append(dt)
        ref = rb[rc >= args.ref_conf]
        hgt = ref[:, 3] - ref[:, 1]
        fx, fy = 0.5 * (ref[:, 0] + ref[:, 2]) + x0, ref[:, 3] + y0
        xi = np.clip(fx.astype(int), 0, len(e["top"]) - 1)
        top, ry = e["top"][xi] + float(e["band0"]), rail_from_edges(fx, e)
        zone = np.where((fy > top - 10) & (fy < ry - 25), "ice", np.where(fy > ry + 150, "bench", "other"))
        rec["heights"] += hgt.tolist()
        rec["zones"] += zone.tolist()
        rec["n_ref"] += len(ref)
        for v, fn in variants.items():
            (b, c), dt = timed(lambda: fn(reg))
            rec["time"][v].append(dt)
            mr, _ = match(ref, b)
            rec["found"][v] += mr.tolist()
            _, md = match(rb, b[c >= args.ref_conf])  # against every reference box, conf >= 0.1
            rec["extra"][v] += int((~md).sum())
        n += 1
        if n % 25 == 0:
            print(f"{n} frames", flush=True)

    hgt, zone = np.array(rec["heights"]), np.array(rec["zones"])
    out = {"frames": n, "ref_boxes": rec["n_ref"], "ref_conf": args.ref_conf, "tiles": [len(xs), len(ys)],
           "ms_per_frame": {v: 1000 * float(np.median(t)) for v, t in rec["time"].items()}}
    print(f"\n{n} frames, {rec['n_ref']} reference boxes (conf >= {args.ref_conf})")
    print("ms/frame (median, GPU): " + "  ".join(f"{v} {m:.0f}" for v, m in out["ms_per_frame"].items()))
    for v in variants:
        f = np.array(rec["found"][v])
        r = {"all": float(f.mean()), "extra_per_frame": rec["extra"][v] / n}
        for lo, hi in H_BINS:
            m = (hgt >= lo) & (hgt < hi)
            r[f"h{lo}-{hi}"] = [float(f[m].mean()) if m.any() else None, int(m.sum())]
        for z in ("ice", "other", "bench"):
            m = zone == z
            r[z] = [float(f[m].mean()) if m.any() else None, int(m.sum())]
        out[v] = r
        print(f"{v:9s} recall {r['all']:.1%}  extra {r['extra_per_frame']:.1f}/frame  " +
              "  ".join(f"{k} {r[k][0]:.1%} (n={r[k][1]})" for k in r if isinstance(r[k], list) and r[k][0] is not None))
    json.dump(out, open(os.path.join(args.game, "track_cache", f"tiles_{int(args.start)}_{int(args.end)}.json"), "w"),
              indent=1)


if __name__ == "__main__":
    sys.exit(main())
