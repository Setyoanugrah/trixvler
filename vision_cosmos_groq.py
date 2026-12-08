#!/usr/bin/env python3
"""Cosmos solver via Groq vision (qwen3.8-27b), CV-assisted.

CV finds the scene objects and shortlists the 3 closest silhouettes per
reference (Hu moments). The shortlist is rendered as a 3-row sheet; Groq only
has to pick 1..3 in each row, which is a job small VLMs do reliably. No pixel
regression, no coordinate guessing.

Input : {"image":"<b64>"} on stdin (same as vision_cosmos.py)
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
TILE = 110
PAD = 8

PROMPT = (
    "Each row of this sheet starts with a reference silhouette (left, on a dark tile). "
    "The three tiles to its right are candidates numbered 1, 2, 3. "
    "For every row pick the candidate whose SILHOUETTE matches the reference "
    "(shape only, ignore color, rotation is allowed). "
    "Answer briefly, then end with {\"r1\":n,\"r2\":n,\"r3\":n}."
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
    cv2.putText(canvas, str(label), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return canvas


def _sheet(img, refs_crops, ranked):
    """ranked[i] = [candidate index, ...] top 3 for ref i."""
    rows = []
    for i in range(3):
        tiles = [_tile(refs_crops[i], "REF%d" % (i + 1), (0, 220, 255))]
        for j, ci in enumerate(ranked[i]):
            d = CAND_CACHE[ci]
            pad = 6
            h, w = img.shape[:2]
            crop = img[max(0, d["y"] - pad):min(h, d["y"] + d["h"] + pad),
                       max(0, d["x"] - pad):min(w, d["x"] + d["w"] + pad)]
            tiles.append(_tile(crop, str(j + 1), (0, 255, 120)))
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def _ask(sheet):
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return None
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    body = {"model": GROQ_MODEL, "temperature": 0, "max_completion_tokens": 1000,
            "reasoning_effort": "low",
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
            out = subprocess.run(
                ["curl", "-s", "--max-time", "45", GROQ_URL,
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
            txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")
            picks = _parse(txt)
            if picks:
                return picks, txt[-80:]
    finally:
        try:
            os.unlink(pf)
        except Exception:
            pass
    return None


def _parse(txt):
    m = re.search(r'"r1"\s*:\s*([123])[^}]*?"r2"\s*:\s*([123])[^}]*?"r3"\s*:\s*([123])', txt or "", re.S)
    if not m:
        return None
    return [int(m.group(i)) for i in (1, 2, 3)]


CAND_CACHE = []


def solve(img_b64):
    t0 = time.time()
    img = cv._decode(img_b64)
    if img is None:
        return None
    refs = cv._ref_contours(img)
    cands = cv._candidates(img)
    if not refs or len(cands) < 3:
        return None

    global CAND_CACHE
    CAND_CACHE = cands
    for d in cands:
        c = cv._core(img, d)
        d["scores"] = [cv2.matchShapes(r, c, cv2.CONTOURS_MATCH_I1, 0) for r in refs] if c is not None else []

    ranked = []
    for ri in range(3):
        order = sorted([i for i, d in enumerate(cands) if d["scores"]], key=lambda i: cands[i]["scores"][ri])
        if not order:
            return None
        ranked.append(order[:3])
    while any(len(r) < 3 for r in ranked):  # too few objects
        return None

    ref_crops = []
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in REF_BOXES:
        ref_crops.append(img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])

    sheet = _sheet(img, ref_crops, ranked)
    ans = _ask(sheet)
    if not ans:
        return None
    picks, raw = ans
    chosen = [ranked[i][picks[i] - 1] for i in range(3)]
    if len(set(chosen)) != 3:
        return None
    pts = [[int(round(cands[ci]["cx"])), int(round(cands[ci]["cy"]))] for ci in chosen]
    scores = [round(float(cands[ci]["scores"][i]), 3) for i, ci in enumerate(chosen)]
    return {"ok": True, "pts": pts, "method": "groq", "votes": 1, "reqs": 1,
            "scores": scores, "raw": raw, "ms": int((time.time() - t0) * 1000)}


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
        r = None
        print(json.dumps({"ok": False, "error": "groq-exc: %s" % str(e)[:120]}))
        return
    print(json.dumps(r or {"ok": False, "error": "groq-no-answer"}))


if __name__ == "__main__":
    main()
