#!/usr/bin/env python3
"""Cosmos solver via Empero (otter-alpha): point at the 3 matching objects.

The model reads the raw 320x380 challenge and returns a centre pixel per
reference. Those points are then snapped to the nearest OpenCV-detected object
centroid so the submitted tap always lands inside a real object.

Input : {"image":"<b64>"}
Output: {"ok":true,"pts":[[x,y]...],"method":"empero","ms":N,...}
"""
import base64
import json
import os
import re
import subprocess
import tempfile
import time

EMP_URL = os.environ.get("EMP_URL", "https://api.empero.org/v1/chat/completions")
EMP_MODEL = os.environ.get("EMP_MODEL", "empero/otter-alpha")
EMP_KEYS = [k.strip() for k in (os.environ.get("EMP_KEY") or os.environ.get("EMP_API_KEY") or "").split(",") if k.strip()]

PROMPT = (
    "320x380 faucet puzzle. TOP strip = references REF1,REF2,REF3 (white silhouettes). In the scene BELOW, "
    "find the object matching each reference by SILHOUETTE (ignore color/rotation). "
    "CRITICAL: saucer/UFO = dome on a wide flat disk, NOT a ringed planet (round ball with thin ring). "
    "comet = round head with ONE pointed tail, NOT a satellite (body with panels). "
    "Do NOT pick the reference icons themselves. "
    "Output ONLY JSON: {\"refs\":[\"name1\",\"name2\",\"name3\"],\"pts\":[[x,y],[x,y],[x,y]]} "
    "with the CENTER pixel of each match."
)


def _parse(txt, w=320, h=380):
    t = txt or ""
    m = re.search(r'\{[^{}]*"pts"[^{}]*\}', t, re.S)
    if m:
        try:
            pts = json.loads(m.group(0))["pts"]
            out = [[int(p[0]), int(p[1])] for p in pts[:3]]
            if len(out) == 3 and all(0 <= x < w and 0 <= y < h for x, y in out):
                return out
        except Exception:
            pass
    cand = []
    for a, b in re.findall(r"\[\s*(-?\d{1,3})\s*,\s*(-?\d{1,3})\s*\]", t):
        x, y = int(a), int(b)
        if 0 <= x < w and 0 <= y < h:
            cand.append([x, y])
    return cand[:3] if len(cand) >= 3 else None


def _snap(img, pts):
    """Move each point onto the nearest detected object centroid (if close)."""
    try:
        import vision_cosmos_cv as cv
        cands = cv._candidates(img)
    except Exception:
        return pts
    if not cands:
        return pts
    out = []
    for x, y in pts:
        best = min(cands, key=lambda d: (d["cx"] - x) ** 2 + (d["cy"] - y) ** 2)
        d2 = (best["cx"] - x) ** 2 + (best["cy"] - y) ** 2
        if d2 <= 70 ** 2:
            out.append([int(round(best["cx"])), int(round(best["cy"]))])
        else:
            out.append([x, y])
    if len({tuple(p) for p in out}) != 3:
        return pts
    return out


def solve(img_b64):
    t0 = time.time()
    if not EMP_KEYS:
        return None
    body = {"model": EMP_MODEL, "temperature": 0, "max_tokens": 500,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img_b64}}]}]}
    fd, pf = tempfile.mkstemp(suffix=".json", prefix="cosemp-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        for key in EMP_KEYS:
            out = subprocess.run(
                ["curl", "-s", "--max-time", "90", EMP_URL,
                 "-H", "Authorization: Bearer " + key,
                 "-H", "Content-Type: application/json",
                 "--data-binary", "@" + pf],
                capture_output=True, text=True).stdout
            try:
                j = json.loads(out)
            except Exception:
                continue
            if "error" in j:
                continue
            msg = j["choices"][0]["message"]
            pts = _parse((msg.get("content") or "") + "\n" + (msg.get("reasoning") or ""))
            if not pts:
                continue
            try:
                import vision_cosmos_cv as cv
                img = cv._decode(img_b64)
                if img is not None:
                    pts = _snap(img, pts)
            except Exception:
                pass
            return {"ok": True, "pts": pts, "method": "empero", "votes": 1, "reqs": 1,
                    "ms": int((time.time() - t0) * 1000)}
    finally:
        try:
            os.unlink(pf)
        except Exception:
            pass
    return None


def main():
    import sys
    raw = sys.stdin.read()
    try:
        img = (json.loads(raw).get("image") or "").split(",", 1)[-1]
    except Exception:
        print(json.dumps({"ok": False, "error": "bad-input"}))
        return
    r = solve(img)
    print(json.dumps(r or {"ok": False, "error": "empero-no-answer"}))


if __name__ == "__main__":
    main()
