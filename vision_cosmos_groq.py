#!/usr/bin/env python3
"""Cosmos solver via Groq vision (qwen3.8-27b).

CV only detects the scene objects and crops them. Every candidate is shown to
the model as a numbered tile in a per-reference row, so the task is pure
shape matching (no pixel regression, no shortlist bias). One Groq call.

Input : {"image":"<b64>"}
Output: {"ok":true,"pts":[[x,y]...],"method":"groq","ms":N,...}
"""
import base64
import json
import os
import re
import subprocess
import tempfile
import time

import cv2
import numpy as np

import vision_cosmos_cv as cv

GROQ_URL = os.environ.get("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_KEYS = [k.strip() for k in (os.environ.get("GROQ_KEY") or "").split(",") if k.strip()]

REF_BOXES = ((0.125, 0.02, 0.41, 0.155),
             (0.42, 0.02, 0.67, 0.155),
             (0.68, 0.02, 0.945, 0.155))
TILE = 90
PAD = 6

PROMPT = (
    "Each row starts with a reference silhouette on the left (REF1/2/3). The tiles to its right "
    "are candidate objects numbered from 1. For each row pick the ONE candidate whose silhouette "
    "matches the reference (shape only, ignore color, rotation is allowed). "
    "Do not describe the candidates. Answer with three numbers, then end with "
    "{\"r1\":n,\"r2\":n,\"r3\":n} using the candidate numbers."
)


def _tile(img, label, color):
    h, w = img.shape[:2]
    canvas = np.full((TILE, TILE, 3), 24, np.uint8)
    s = min((TILE - 2 * PAD) / max(w, 1), (TILE - 2 * PAD) / max(h, 1))
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (TILE - nw) // 2, (TILE - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = res
    cv2.rectangle(canvas, (0, 0), (TILE - 1, TILE - 1), (90, 90, 110), 1)
    cv2.putText(canvas, str(label), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return canvas


def _sheet(img, refs_crops, cands):
    rows = []
    h, w = img.shape[:2]
    for i in range(3):
        tiles = [_tile(refs_crops[i], "REF%d" % (i + 1), (0, 220, 255))]
        for j, d in enumerate(cands):
            crop = img[max(0, d["y"] - PAD):min(h, d["y"] + d["h"] + PAD),
                       max(0, d["x"] - PAD):min(w, d["x"] + d["w"] + PAD)]
            tiles.append(_tile(crop, j + 1, (0, 255, 120)))
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def _ask(sheet):
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return None
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    body = {"model": GROQ_MODEL, "temperature": 0, "max_completion_tokens": 400,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "Precise visual matcher. Be brief."},
                {"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": uri}}]}]}
    fd, pf = tempfile.mkstemp(suffix=".json", prefix="cosgroq-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        for key in (GROQ_KEYS or [""]):
            for attempt in range(3):
                out = subprocess.run(
                    ["curl", "-s", "--max-time", "45", GROQ_URL,
                     "-H", "Authorization: Bearer " + key,
                     "-H", "Content-Type: application/json",
                     "--data-binary", "@" + pf],
                    capture_output=True, text=True).stdout
                try:
                    j = json.loads(out)
                except Exception:
                    j = {"error": {"message": "bad-json: " + out[:80]}}
                if "error" not in j:
                    break
                msg = str(j.get("error"))[:160]
                try:
                    with open("/tmp/cosmos_groq.err", "a") as ef:
                        ef.write("%s attempt=%d %s\n" % (time.strftime("%H:%M:%S"), attempt + 1, msg))
                except Exception:
                    pass
                if "429" not in msg and "rate" not in msg.lower():
                    break
                time.sleep(3 + 2 * attempt)
            if "error" in j:
                continue
            msg = j["choices"][0]["message"]
            txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")
            picks = _parse(txt, CAND_COUNT[0])
            if picks:
                return picks, txt[-80:]
    finally:
        try:
            os.unlink(pf)
        except Exception:
            pass
    return None


def _parse(txt, n):
    m = re.search(r'"r1"\s*:\s*(\d+)[^}]*?"r2"\s*:\s*(\d+)[^}]*?"r3"\s*:\s*(\d+)', txt or "", re.S)
    if m:
        vals = [int(m.group(i)) for i in (1, 2, 3)]
    else:
        nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", txt or "")]
        vals = nums[:3]
    if len(vals) != 3 or len(set(vals)) != 3:
        return None
    if any(v < 1 or v > n for v in vals):
        return None
    return vals


CAND_COUNT = (0,)


def solve(img_b64):
    t0 = time.time()
    img = cv._decode(img_b64)
    if img is None:
        return None
    refs = cv._ref_contours(img)
    cands = cv._candidates(img)
    if not refs or len(cands) < 3:
        return None
    global CAND_COUNT
    CAND_COUNT = (len(cands),)

    h, w = img.shape[:2]
    ref_crops = [img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
                 for x0, y0, x1, y1 in REF_BOXES]

    sheet = _sheet(img, ref_crops, cands)
    ans = _ask(sheet)
    if not ans:
        return None
    picks, raw = ans
    chosen = [cands[n - 1] for n in picks]
    pts = [[int(round(d["cx"])), int(round(d["cy"]))] for d in chosen]
    return {"ok": True, "pts": pts, "method": "groq", "votes": 1, "reqs": 1,
            "picks": picks, "raw": raw, "ms": int((time.time() - t0) * 1000)}


def main():
    import sys
    raw = sys.stdin.read()
    try:
        img = (json.loads(raw).get("image") or "").split(",", 1)[-1]
    except Exception:
        print(json.dumps({"ok": False, "error": "bad-input"}))
        return
    if not GROQ_KEYS:
        print(json.dumps({"ok": False, "error": "no-groq-key"}))
        return
    try:
        r = solve(img)
    except Exception as e:
        print(json.dumps({"ok": False, "error": "groq-exc: %s" % str(e)[:120]}))
        return
    print(json.dumps(r or {"ok": False, "error": "groq-no-answer"}))


if __name__ == "__main__":
    main()
