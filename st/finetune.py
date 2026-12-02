"""Fine-tune PARSeq on jersey crops with a visible number.

  python -m st.finetune CACHE_DIR --split team|time|all [--epochs 30] [--out models/parseq_jersey.pt]

Training data: CACHE_DIR/vis/visible.json (tid, k, team, number per crop), made by marking the
st.sheets/vis grids by eye. Splits, for honest scoring:
  team  train on team A, test on team B (a different jersey style and different numbers)
  time  train on crops before START+200 s, test on the rest (same players: optimistic)
  all   train on everything (for use), no test

Each training sample uses a random torso window around the reader's variants plus light
photometric and geometric jitter; the reader's own preprocessing does the rest.
"""

import argparse
import json
import os
import random

import cv2
import numpy as np
import torch

from . import reader
from .autolabel import VARIANTS


def load(cache):
    meta = json.load(open(os.path.join(cache, "meta.json")))
    items = json.load(open(os.path.join(cache, "vis", "visible.json")))
    for it in items:
        it["img"] = cv2.imread(os.path.join(cache, "crops", f"{it['tid']}_{it['k']}.jpg"))
        it["t"] = meta["start"] + it["k"] / meta["fps"]
    return meta, items


def jitter(img, rng):
    win, mode = VARIANTS[rng.randrange(len(VARIANTS))]
    y0, y1, x0, x1 = win
    d = lambda: rng.uniform(-0.05, 0.05)
    win = (max(0, y0 + d()), min(1, y1 + d()), max(0, x0 + d()), min(1, x1 + d()))
    im = img.astype(np.float32)
    im = im * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (3, 3), 0)
    if rng.random() < 0.5:
        h, w = im.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), 1.0)
        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return reader.prep(im, mode, win)


def best_read(m, imgs):
    """Most confident digit read over VARIANTS, per image."""
    best = [(None, 0.0)] * len(imgs)
    for win, mode in VARIANTS:
        for i, (_, conf, num) in enumerate(reader.read(imgs, mode, window=win)):
            if num is not None and conf > best[i][1]:
                best[i] = (num, conf)
    return best


def score(m, test):
    reads = best_read(m, [it["img"] for it in test])
    lab = [it["number"] for it in test]
    out = {}
    for th in [0.0, 0.5, 0.8, 0.9, 0.95]:
        acc = [(r[0], l) for r, l in zip(reads, lab) if r[0] is not None and r[1] >= th]
        ok = sum(a == b for a, b in acc)
        out[th] = (len(acc), ok / max(len(acc), 1), ok / len(test))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--split", default="team")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    meta, items = load(args.cache)
    if args.split == "team":
        train = [i for i in items if i["team"] == "A"]
        test = [i for i in items if i["team"] == "B"]
    elif args.split == "time":
        cut = meta["start"] + 200
        train = [i for i in items if i["t"] < cut]
        test = [i for i in items if i["t"] >= cut]
    else:
        train, test = items, []
    print(f"train {len(train)}  test {len(test)}")

    m = reader.model()
    if test:
        print("before:", {k: f"n={v[0]} prec={v[1]:.3f} recall={v[2]:.3f}" for k, v in score(m, test).items()})
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(0)
    torch.manual_seed(0)
    steps = args.epochs * max(1, len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    m.train()
    step = 0
    for ep in range(args.epochs):
        rng.shuffle(train)
        tot = 0.0
        for s in range(0, len(train) - args.batch + 1, args.batch):
            b = train[s:s + args.batch]
            x = torch.stack([jitter(it["img"], rng) for it in b]).cuda()
            loss = m.training_step((x, [it["number"] for it in b]), step)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += float(loss)
        if ep % 5 == 4 or ep == args.epochs - 1:
            msg = f"epoch {ep + 1} loss {tot / max(1, len(train) // args.batch):.3f}"
            if test:
                m.eval()
                msg += " " + str({k: f"n={v[0]} prec={v[1]:.3f} rec={v[2]:.3f}" for k, v in score(m, test).items()
                                  if k in (0.0, 0.9)})
                m.train()
            print(msg, flush=True)
    m.eval()
    if test:
        print("after:", {k: f"n={v[0]} prec={v[1]:.3f} recall={v[2]:.3f}" for k, v in score(m, test).items()})
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models",
                                   f"parseq_jersey_{args.split}.pt")
    torch.save(m.state_dict(), out)
    print("saved", out)


if __name__ == "__main__":
    main()
