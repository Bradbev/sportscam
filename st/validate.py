"""Manual validation of on/off-ice times: builds the ground truth that ledgers are scored against.

  python -m st.validate CACHE_DIR [--seed ledger.json] [--port 8765] [--no-browser]

Opens a local page with the review video (track boxes with the by-eye numbers) and a timeline
with one row per player. CACHE_DIR/truth.json starts as a copy of the seed ledger's shifts, with
every shift edge (a crossing of the boards) unverified. Step through the edges, confirm each or
move it to the right moment, delete or add shifts, and mark a player done once their whole row is
right. The page saves truth.json on every change. Score ledgers against it with st.score.

The review video is CACHE_DIR/review.mp4; it is rendered (st.debugvid --no-ledger) if missing.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import webbrowser
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def seed_truth(ledger_path, carry=None):
    """Truth from a ledger's shifts (all unverified). With carry (another truth.json, e.g. from a
    shorter clip of the same game), that truth replaces the ledger inside its own time window, with
    its confirmations; shifts running across the window's edges are joined."""
    led = json.load(open(ledger_path))
    t0, t1 = led["t0"], led["t1"]
    shifts = {k: [{"on": a, "off": b, "on_ok": False, "off_ok": False} for a, b in p["shifts"]]
              for k, p in led["players"].items()}
    info = {k: (p["team"], p["number"]) for k, p in led["players"].items()}
    seed = os.path.basename(ledger_path)
    if carry:
        old = json.load(open(carry))
        c0, c1 = old["t0"], old["t1"]
        seed += f" + {os.path.basename(os.path.dirname(os.path.abspath(carry)))}/truth.json ({c0:g}-{c1:g} s)"
        for k, p in old["players"].items():
            info.setdefault(k, (p["team"], p["number"]))
        for k in info:
            out = []
            for s in shifts.get(k, []):  # ledger outside the carried window
                if s["on"] < c0:
                    out.append(dict(s, off=min(s["off"], c0)))
                if s["off"] > c1:
                    out.append(dict(s, on=max(s["on"], c1)))
            out += [dict(s) for s in old["players"].get(k, {}).get("shifts", [])]
            out.sort(key=lambda s: s["on"])
            joined = []
            for s in out:
                if joined and abs(joined[-1]["off"] - s["on"]) < 1e-6 and s["on"] in (c0, c1):
                    joined[-1].update(off=s["off"], off_ok=s["off_ok"])
                else:
                    joined.append(s)
            shifts[k] = [s for s in joined if s["off"] - s["on"] > 1e-6]
    players = {k: {"team": info[k][0], "number": info[k][1], "done": False, "shifts": shifts.get(k, [])}
               for k in info}
    return {"t0": t0, "t1": t1, "seed": seed, "players": players}


def player_boxes(cache):
    """key ("A#17") -> {frame: [x0, y0, x1, y1]} in review-video pixels, from the track labels
    (by-eye labels.json, else the reader's autolabels.json)."""
    from .debugvid import SC
    from .ledger import default_labels, load_labels, number_rows
    from .teams import load_tracks
    path = default_labels(cache)
    if not path:
        return {}
    tr = load_tracks(cache)
    out = {}
    for (team, num), rows in number_rows(tr, load_labels(path)).items():
        out[f"{team}#{num}"] = {int(tr.frame[i]): [round(float(c) * SC, 1) for c in tr.box[i]] for i in rows}
    return out


def make_handler(cache, seed_path, carry=None):
    truth_path = os.path.join(cache, "truth.json")
    video = os.path.join(cache, "review.mp4")
    meta = json.load(open(os.path.join(cache, "meta.json")))
    led = json.load(open(seed_path))
    boxes = player_boxes(cache)
    if not os.path.exists(truth_path):
        json.dump(seed_truth(seed_path, carry), open(truth_path, "w"), indent=1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(open(os.path.join(HERE, "validate.html"), "rb").read(), "text/html; charset=utf-8")
            elif self.path == "/data":
                truth = json.load(open(truth_path))
                data = {"truth": truth, "meta": meta,
                        "pred": {k: p["shifts"] for k, p in led["players"].items()},
                        "crossings": {k: p.get("crossings", []) for k, p in led["players"].items()},
                        "events": led.get("crossings", {}), "seen": led.get("seen_on_ice", {})}
                self._send(json.dumps(data).encode(), "application/json")
            elif self.path.startswith("/boxes"):
                key = parse_qs(urlparse(self.path).query).get("key", [""])[0]
                self._send(json.dumps(boxes.get(key, {})).encode(), "application/json")
            elif self.path.startswith("/video"):
                self._video()
            else:
                self._send(b"not found", "text/plain", 404)

        def _video(self):
            size = os.path.getsize(video)
            a, b = 0, size - 1
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    a = int(m.group(1))
                    b = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:
                    a = max(0, size - int(m.group(2)))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            try:
                with open(video, "rb") as f:
                    f.seek(a)
                    left = b - a + 1
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

        def do_POST(self):
            if self.path != "/save":
                return self._send(b"not found", "text/plain", 404)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            truth = json.loads(body)  # validate before writing
            tmp = truth_path + ".tmp"
            json.dump(truth, open(tmp, "w"), indent=1)
            os.replace(tmp, truth_path)
            self._send(b"ok", "text/plain")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--seed", default=None, help="ledger to start truth.json from (default ledger.json)")
    ap.add_argument("--carry", default=None, help="truth.json from a shorter clip of the same game to "
                    "copy in when truth.json is first created")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    seed = args.seed or os.path.join(args.cache, "ledger.json")
    if not os.path.exists(os.path.join(args.cache, "review.mp4")):
        print("rendering review.mp4 ...")
        subprocess.check_call([sys.executable, "-m", "st.debugvid", args.cache,
                               os.path.join(args.cache, "review.mp4"), "--no-ledger"], cwd=os.path.dirname(HERE))
    handler = make_handler(args.cache, seed, args.carry)
    ThreadingHTTPServer.allow_reuse_address = False  # on Windows reuse lets a second server share a busy port
    for port in range(args.port, args.port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            print(f"port {port} is busy (another validation page still running?); trying {port + 1}")
    else:
        sys.exit("no free port")
    url = f"http://127.0.0.1:{port}/"
    print(f"validation page: {url}  (saving to {os.path.join(args.cache, 'truth.json')}; Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
