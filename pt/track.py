"""Player-tracking spike, pass 2: run trackers offline on the cached detections.

  python -m pt.track CACHE [--trackers bytetrack,botsort,ocsort,eiou,...] [--buffer 30]

Every tracker sees the same boxes (pt.extract), so differences are the tracker's alone. Each
writes CACHE/tid_<name>.npy: one track id per detection row of dets.npz (-1 = not in a track).

Trackers are ultralytics' (8.4 ships ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, FastTrack,
TrackTrack). None of them gets the image here, so camera-motion compensation and ReID are off;
the camera is fixed, so GMC isn't needed.

`eiou` is ByteTrack matched on expanded boxes (the core idea of Deep-EIoU, built for fast
sports motion): both boxes are grown by EXPAND of their size on each side before the IoU, so a
fast skater whose boxes don't overlap between frames can still match.
"""

import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

from ultralytics.cfg import get_cfg  # noqa: F401  (ensures ultralytics config is importable)
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml


class Dets:
    """The minimal Results-like object the ultralytics trackers read."""

    def __init__(self, xyxy, conf):
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = np.zeros(len(conf), np.float32)
        xy = 0.5 * (self.xyxy[:, :2] + self.xyxy[:, 2:])
        self.xywh = np.concatenate([xy, self.xyxy[:, 2:] - self.xyxy[:, :2]], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return Dets(self.xyxy[m], self.conf[m])


def expanded_iou_dist(tracks, dets, expand):
    if not tracks or not dets:
        return np.zeros((len(tracks), len(dets)), np.float32)
    a = np.array([t.xyxy for t in tracks], np.float32)
    b = np.array([d.xyxy for d in dets], np.float32)

    def grow(x):
        w = (x[:, 2] - x[:, 0])[:, None]
        h = (x[:, 3] - x[:, 1])[:, None]
        return x + np.concatenate([-w, -h, w, h], axis=1) * expand

    a, b = grow(a), grow(b)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return 1 - inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-6)


def make_tracker(name, buffer, fps, expand):
    base = {"eiou": "bytetrack"}.get(name, name)
    cfg = SimpleNamespace(**YAML.load(check_yaml(f"{base}.yaml")))
    cfg.track_buffer = buffer
    cfg.with_reid = False
    if hasattr(cfg, "gmc_method"):
        cfg.gmc_method = "none"
    cls = TRACKER_MAP[cfg.tracker_type]
    if name == "eiou":
        from ultralytics.trackers.utils import matching

        class EIoU(cls):
            def get_dists(self, tracks, detections):
                d = expanded_iou_dist(tracks, detections, expand)
                if self.args.fuse_score:
                    d = matching.fuse_score(d, detections)
                return d
        cls = EIoU
    try:
        return cls(args=cfg, frame_rate=int(round(fps)))
    except TypeError:
        return cls(cfg)


def run(cache, name, buffer, expand, suffix=""):
    d = np.load(os.path.join(cache, "dets.npz"))
    frame, box, conf = d["frame"], d["box"], d["conf"]
    fps = 25.0
    tid = np.full(len(frame), -1, np.int32)
    tr = make_tracker(name, buffer, fps, expand)
    order = np.argsort(frame, kind="stable")
    bounds = np.searchsorted(frame[order], np.arange(frame.max() + 2))
    t0 = time.time()
    for k in range(frame.max() + 1):
        rows = order[bounds[k]:bounds[k + 1]]
        out = tr.update(Dets(box[rows], conf[rows]), None)
        if len(out):
            idx = out[:, -1].astype(int)
            tid[rows[idx]] = out[:, 4].astype(int)
    np.save(os.path.join(cache, f"tid_{name}{suffix}.npy"), tid)
    n = len(np.unique(tid[tid >= 0]))
    print(f"{name}{suffix}: {n} tracks, {np.mean(tid >= 0):.0%} of boxes tracked, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--trackers", default="bytetrack,botsort,ocsort,eiou")
    ap.add_argument("--buffer", type=int, default=30, help="frames a lost track stays re-findable")
    ap.add_argument("--expand", type=float, default=0.3, help="eiou: box growth per side, as a share of size")
    ap.add_argument("--suffix", default="", help="added to the output name, for sweeps")
    args = ap.parse_args()
    for name in args.trackers.split(","):
        run(args.cache, name, args.buffer, args.expand, args.suffix)


if __name__ == "__main__":
    sys.exit(main())
