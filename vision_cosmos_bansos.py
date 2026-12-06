#!/usr/bin/env python3
"""SF Cosmos solver untuk trixvler — endpoint /solve-cosmos.
Backend: bansos.gratis, ENSEMBLE paralel (qwen4-max + kimi + claude).
Per titik butuh >=2 model sepakat (<=30px); kalau tidak -> ok:false (jangan submit).
Blob-snap via cv2 biar titik pas di pusat objek.
Input (stdin): {"image":"<b64>"}
Output: {"ok":true,"pts":[[x,y],[x,y],[x,y]],"method":"vlm","votes":N,"reqs":N,"ms":ms}
"""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("BANSOS_URL", "https://bansos.gratis/v1/chat/completions")


def _collect_keys(name):
    vals = []
    v = (os.environ.get(name) or "").strip()
    if v:
        vals.extend(x.strip() for x in v.split(",") if x.strip())
    for p in ("/tmp/mc/bansos.env", "/home/runner/bansos.env", os.path.expanduser("~/.bansos.env")):
        try:
            for ln in open(p):
                ln = ln.strip()
                if ln.startswith(name + "="):
                    vals.extend(x.strip() for x in ln.split("=", 1)[1].split(",") if x.strip())
        except Exception:
            pass
    return vals


KEYS = []
for _src in ("BANSOS_KEY", "BANSOS_KEY_BACKUP", "BANSOS_KEYS"):
    for _k in _collect_keys(_src):
        if _k and _k not in KEYS:
            KEYS.append(_k)
KEY = KEYS[0] if KEYS else os.environ.get("BANSOS_KEY", "")
MODELS = [m.strip() for m in os.environ.get(
    "BANSOS_MODELS", "qwen4-max,kimi-k3.1-pro,claude-fable-5.2").split(",") if m.strip()]
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

PROMPT = (
    "320x380 faucet puzzle. TOP strip = references REF1,REF2,REF3. In the scene BELOW, "
    "find the object matching each reference by SILHOUETTE (ignore color/rotation). "
    "CRITICAL shape rules: "
    "(a) saucer/UFO = dome on a wide flat disk; NOT a ringed planet/Saturn = round ball "
    "with a thin elliptical ring. "
    "(b) comet/teardrop = round head with ONE pointed tail; NOT a satellite/rocket = body "
    "with solar panels/wings. "
    "Pick by these silhouettes, not by guesses. Do NOT pick the reference icons themselves. "
    "Step 1: name REF1,REF2,REF3 (1-2 words each). Step 2: give scene center pixel of "
    "each match. Output ONLY JSON: "
    "{\"refs\":[\"..\",\"..\",\"..\"],\"pts\":[[x,y],[x,y],[x,y]]}")


def parse(txt):
    pts = None
    m = re.search(r'\{[^{}]*"pts"[^{}]*\}', txt or "", re.S)
    if m:
        try:
            pts = json.loads(m.group(0))["pts"]
        except Exception:
            pass
    if not pts:
        m = re.findall(r"\[\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*"
                       r"(?:,\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*){2}\]", txt or "", re.S)
        if m:
            try:
                pts = json.loads(m[-1])
            except Exception:
                pass
    if not pts:
        cand = []
        for a, b in re.findall(r"\[\s*(-?\d{1,3})\s*,\s*(-?\d{1,3})\s*\]", txt or ""):
            x, y = int(a), int(b)
            if 0 <= x <= 319 and 60 <= y <= 379:
                cand.append([x, y])
        pts = cand[:3] if len(cand) >= 3 else None
    if not pts or len(pts) != 3:
        return None
    return [[max(0, min(319, int(round(p[0])))), max(60, min(379, int(round(p[1]))))]
            for p in pts]


def ask(img, model):
    body = {"model": model, "temperature": 0, "max_tokens": 500,
            "messages": [
                {"role": "system",
                 "content": "You are a precise vision locator. Output JSON only."},
                {"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url",
                     "image_url": {"url": "data:image/jpeg;base64," + img}}]}]}
    fd, pf = tempfile.mkstemp(suffix=".json", prefix="cos-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        use = KEYS or [KEY]
        last = ""
        for i, k in enumerate(use):
            out = subprocess.run(
                ["curl", "-s", "--max-time", "50", URL,
                 "-H", "Authorization: Bearer " + k,
                 "-H", "Content-Type: application/json",
                 "-H", "User-Agent: " + UA, "--data-binary", "@" + pf],
                capture_output=True, text=True).stdout
            last = out
            try:
                txt = json.loads(out)["choices"][0]["message"].get("content") or ""
            except Exception:
                txt = ""
            if txt.strip():
                return txt
            if i < len(use) - 1:
                time.sleep(0.4)
        return (last or "")[:120]
    finally:
        try:
            os.unlink(pf)
        except Exception:
            pass


def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def consensus(results):
    """results: list pts valid (masing2 3 titik). Per slot butuh >=2 sepakat."""
    if len(results) < 2:
        return None
    final = []
    for i in range(3):
        ps = [r[i] for r in results]
        best, bestcnt = None, 0
        for a in ps:
            grp = [b for b in ps if dist(a, b) <= 30]
            if len(grp) > bestcnt:
                bestcnt, best = len(grp), grp
        if bestcnt < 2 or not best:
            return None
        final.append([int(round(sum(p[0] for p in best) / len(best))),
                      int(round(sum(p[1] for p in best) / len(best)))])
    if len({tuple(p) for p in final}) < 3:
        return None
    return final


def snap(img_b64, pts):
    try:
        import cv2
        import numpy as np
        buf = np.frombuffer(base64.b64decode(img_b64), np.uint8)
        g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        H, W = g.shape[:2]
        diff = cv2.absdiff(g, cv2.GaussianBlur(g, (0, 0), 12))
        _, th = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        th[0:60, :] = 0
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cents = []
        for c in cnts:
            if cv2.contourArea(c) >= 150:
                mo = cv2.moments(c)
                if mo["m00"]:
                    cents.append((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]))
        out = []
        for p in pts:
            best, bd = None, 1e9
            for cx, cy in cents:
                d = (cx - p[0]) ** 2 + (cy - p[1]) ** 2
                if d < bd:
                    bd, best = d, (cx, cy)
            if best and bd <= 625:
                out.append([int(best[0]), int(best[1])])
            else:
                out.append([int(p[0]), int(p[1])])
        if len({tuple(q) for q in out}) == 3:
            return out
    except Exception:
        pass
    return pts


def main():
    t0 = time.time()
    raw = sys.stdin.read()
    try:
        img = (json.loads(raw).get("image") or "").split(",", 1)[-1]
    except Exception:
        print(json.dumps({"ok": False, "error": "bad-input"}))
        return
    if not img:
        print(json.dumps({"ok": False, "error": "no-image"}))
        return
    reqs = len(MODELS)
    results = []
    try:
        with ThreadPoolExecutor(max_workers=len(MODELS)) as ex:
            futs = {m: ex.submit(ask, img, m) for m in MODELS}
            for m, f in futs.items():
                try:
                    txt = f.result(timeout=55)
                except Exception:
                    txt = ""
                pts = parse(txt)
                if pts and len({tuple(q) for q in pts}) == 3:
                    results.append(pts)
    except Exception:
        pass
    final = consensus(results)
    if final:
        final = snap(img, final)
        print(json.dumps({"ok": True, "pts": final, "method": "vlm",
                          "votes": len(results), "reqs": reqs,
                          "ms": int((time.time() - t0) * 1000)}))
        return
    print(json.dumps({"ok": False, "error": "no-consensus",
                      "votes": len(results), "reqs": reqs,
                      "ms": int((time.time() - t0) * 1000)}))


if __name__ == "__main__":
    main()
