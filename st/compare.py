"""Compare a ledger against the by-eye ledger, per player-second.

  python -m st.compare CACHE_DIR LEDGER.json [--eye ledger.json]
"""

import argparse
import json
import os

import numpy as np


def compare(eye, other):
    E, A = eye["players"], other["players"]
    rows, agree, tot = [], 0, 0
    for k, p in sorted(E.items()):
        e = np.array(p["state"])
        if k in A:
            a = np.array(A[k]["state"])
            ag = (a == e).mean()
            agree += (a == e).sum()
            rows.append((k, int((e == 1).sum()), int((a == 1).sum()), f"{ag:.2f}"))
        else:
            agree += (e == 0).sum()  # missing player = always off
            rows.append((k, int((e == 1).sum()), "-", "missing"))
        tot += len(e)
    extra = {k: int((np.array(A[k]["state"]) == 1).sum()) for k in A if k not in E}
    return agree / tot, rows, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("ledger")
    ap.add_argument("--eye", default=None)
    args = ap.parse_args()
    eye = json.load(open(args.eye or os.path.join(args.cache, "ledger.json")))
    other = json.load(open(args.ledger))
    score, rows, extra = compare(eye, other)
    for r in rows:
        print(f"{r[0]:7s} eye-on {r[1]:4d}  other-on {str(r[2]):>4s}  agree {r[3]}")
    print(f"spurious: {extra}")
    print(f"per player-second agreement (missing players count as always off): {score:.3f}")


if __name__ == "__main__":
    main()
