"""Jersey number reader: pretrained PARSeq (scene text) on the torso part of a person crop.

The model comes from torch.hub (baudm/parseq, cached in ~/.cache/torch/hub); it reads any text,
so the output is accepted only when it is 1-2 digits. Confidence is the product of the
per-character probabilities (including end-of-sequence).

Crops are the upper 65% of a person box (as saved by st.bench_extract). The back number sits in
the lower part of that, below the name bar.
"""

import os

import cv2
import numpy as np
import torch

_model = None
# Fine-tuned weights (st.finetune); set ST_READER_WEIGHTS="" to use the stock model.
WEIGHTS = os.environ.get("ST_READER_WEIGHTS", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "parseq_jersey_all.pt"))

# torso window inside the upper-body crop, as fractions (y0, y1, x0, x1)
TORSO = (0.35, 1.0, 0.1, 0.9)


def model():
    global _model
    if _model is None:
        _model = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True).eval().cuda()
        if WEIGHTS and os.path.exists(WEIGHTS):
            _model.load_state_dict(torch.load(WEIGHTS, map_location="cuda"))
    return _model


def prep(crop, mode="pad", window=None):
    """BGR crop -> normalised 3x32x128 tensor.

    mode: 'pad' keeps aspect (pads to 4:1), 'stretch' squashes to 4:1, 'half' squashes to 2:1
    and pads the rest."""
    h, w = crop.shape[:2]
    y0, y1, x0, x1 = window or TORSO
    t = crop[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    if t.size == 0:
        t = crop
    if mode == "half":
        th, tw = t.shape[:2]
        t = cv2.resize(t, (max(1, 2 * th), th))
        mode = "pad"
    if mode == "pad":
        th, tw = t.shape[:2]
        W = max(tw, 4 * th)
        pad = (W - tw) // 2
        t = cv2.copyMakeBorder(t, 0, 0, pad, W - tw - pad, cv2.BORDER_REPLICATE)
    t = cv2.resize(t, (128, 32), interpolation=cv2.INTER_CUBIC)
    t = cv2.cvtColor(t, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy((t - 0.5) / 0.5).permute(2, 0, 1)


@torch.inference_mode()
def read(crops, mode="pad", batch=128, window=None):
    """List of BGR crops -> list of (text, conf, number_or_None)."""
    m = model()
    out = []
    for s in range(0, len(crops), batch):
        x = torch.stack([prep(c, mode, window) for c in crops[s:s + batch]]).cuda()
        probs = m(x).softmax(-1)
        texts, cps = m.tokenizer.decode(probs)
        for txt, cp in zip(texts, cps):
            conf = float(cp.prod())
            num = txt if (txt.isdigit() and 1 <= len(txt) <= 2) else None
            out.append((txt, conf, num))
    return out
