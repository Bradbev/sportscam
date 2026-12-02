"""Player-tracking spike: an appearance embedding per detected box, at full resolution.

  python -m pt.embed CACHE [--model vit_small_patch14_dinov2.lvd142m] [--min-h 24]

Re-decodes the cache's frames (same segments and region as pt.extract), crops every box of
dets.npz at full resolution, resizes it to 252x112 (h x w) and runs a generic, frozen image
model on it: DINOv2 ViT-S/14 by default (no fine-tuning, no person-ReID training). Writes
CACHE/emb.npy: one L2-normalised float16 row per detection (zeros for boxes under --min-h px).
"""

import argparse
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import torch

from af.extract_dets import band_matrix, probe
from .extract import reader

H, W = 252, 112
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--min-h", type=float, default=24)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    import json
    import timm

    meta = json.load(open(os.path.join(args.cache, "meta.json")))
    d = np.load(os.path.join(args.cache, "dets.npz"))
    frame, box = d["frame"], d["box"]
    segs = [tuple(s) for s in meta["segments"]]
    w, h, _, _ = probe(segs[0][0])
    x0, y0, x1, y1 = meta["region"]
    M, _ = band_matrix(w, h, meta["rotation"], y0)
    rw, rh = x1 - x0, y1 - y0

    model = timm.create_model(args.model, pretrained=True, num_classes=0, img_size=(H, W)).cuda().eval().half()
    dim = model.num_features
    emb = np.zeros((len(frame), dim), np.float16)
    order = np.argsort(frame, kind="stable")
    bounds = np.searchsorted(frame[order], np.arange(frame.max() + 2))

    q = queue.Queue(maxsize=8)
    threading.Thread(target=reader, args=(segs, w, h, meta["fps"], q), daemon=True).start()
    pend_img, pend_row = [], []

    def flush():
        if not pend_img:
            return
        x = torch.from_numpy(np.stack(pend_img)).cuda().half().permute(0, 3, 1, 2)
        with torch.no_grad():
            f = model(x).float()
        f = torch.nn.functional.normalize(f, dim=1).cpu().numpy().astype(np.float16)
        emb[np.array(pend_row)] = f
        pend_img.clear()
        pend_row.clear()

    t0 = time.time()
    n = 0
    while True:
        item = q.get()
        if item is None:
            break
        k, fr = item
        reg = cv2.warpAffine(fr, M, (rw, rh))
        for i in order[bounds[k]:bounds[k + 1]]:
            b = box[i].astype(int)
            if b[3] - b[1] < args.min_h:
                continue
            cr = reg[max(b[1], 0):b[3], max(b[0], 0):b[2]]
            if cr.size == 0:
                continue
            cr = cv2.resize(cr, (W, H), interpolation=cv2.INTER_AREA if cr.shape[0] > H else cv2.INTER_LINEAR)
            pend_img.append(((cr[..., ::-1].astype(np.float32) / 255 - MEAN) / STD))
            pend_row.append(i)
            if len(pend_img) >= args.batch:
                flush()
        n += 1
        if n % 500 == 0:
            print(f"{n} frames {n / (time.time() - t0):.1f} fps", flush=True)
    flush()
    np.save(os.path.join(args.cache, "emb.npy"), emb)
    print(f"done: {n} frames, {(np.abs(emb).sum(1) > 0).sum()} boxes embedded, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
