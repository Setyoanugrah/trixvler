#!/usr/bin/env python3
"""Cosmos solver via Groq vision (qwen3.8-27b).

CV detects the scene objects, crops each one tight to its solid core, and lays
out one row per reference: [REF] [candidate 1..N]. Groq only matches shapes and
returns numbers; coordinates come from the CV centroids (no pixel guessing).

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

SUBQ_URL = os.environ.get("SUBQ_URL", "https://api.subq.ai/v1/chat/completions")
SUBQ_MODEL = os.environ.get("SUBQ_MODEL", "subq-savant-1.4")
SUBQ_KEY = (os.environ.get("SUBQ_KEY") or "").strip()

REF_BOXES = ((0.125, 0.02, 0.41, 0.155),
             (0.42, 0.02, 0.67, 0.155),
             (0.68, 0.02, 0.945, 0.155))
TILE = 100
PAD = 5
FILL = 0.86

PROMPT = (
    "Shape-matching sheet. Each row starts with a reference silhouette on the left (REF1/2/3); "
    "the tiles to its right are scene candidates numbered from 1. Pick, per row, the candidate "
    "whose SILHOUETTE matches the reference: ignore color, rotation and 3D shading. "
    "Shape rules: satellite = body with two solar panels; rocket = pointed nose with side fins; "
    "saucer/UFO = dome on a wide flat disk; ringed planet = round ball with a thin ring; "
    "comet/teardrop = round head with one pointed tail; crescent = curved moon, no head; "
    "star = five sharp points; sun = round ball with short triangular rays. "
    "Do not pick a look-alike with a different structure. Answer with three numbers, then end "
    "with {\"r1\":n,\"r2\":n,\"r3\":n} using the candidate numbers."
)


def _tile(img, label, color):
    h, w = img.shape[:2]
    canvas = np.full((TILE, TILE, 3), 18, np.uint8)
    s = FILL * TILE / max(w, h, 1)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (TILE - nw) // 2, (TILE - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = res
    cv2.rectangle(canvas, (0, 0), (TILE - 1, TILE - 1), (90, 90, 110), 1)
    cv2.putText(canvas, str(label), (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return canvas


def _ref_crops(img):
    """Crop each reference tight around its white silhouette (badge excluded)."""
    h, w = img.shape[:2]
    out = []
    for x0, y0, x1, y1 in REF_BOXES:
        box = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        if box.size == 0:
            return None
        g = cv2.cvtColor(box, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(g, 175, 255, cv2.THRESH_BINARY)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c)
        p = 4
        out.append(box[max(0, by - p):by + bh + p, max(0, bx - p):bx + bw + p])
    return out


def _object_crops(img, cands):
    """Tight crop around each object's solid core (same pad as cv._core)."""
    h, w = img.shape[:2]
    out = []
    for d in cands:
        x0, y0 = max(0, d["x"] - 6), max(0, d["y"] - 6)
        x1 = min(w, d["x"] + d["w"] + 7)
        y1 = min(h, d["y"] + d["h"] + 7)
        box = img[y0:y1, x0:x1]
        if box.size == 0:
            out.append(None)
            continue
        g = cv2.cvtColor(box, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            out.append(box)
            continue
        c = max(cs, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c)
        bh_, bw_ = box.shape[:2]
        cx0, cy0 = max(0, bx - PAD), max(0, by - PAD)
        crop = box[cy0:min(bh_, by + bh + PAD), cx0:min(bw_, bx + bw + PAD)]
        out.append(crop if crop.size else box)
    return out


def _sheet(refs_crops, obj_crops):
    rows = []
    for i in range(3):
        tiles = [_tile(refs_crops[i], "REF%d" % (i + 1), (0, 220, 255))]
        for j, crop in enumerate(obj_crops):
            tiles.append(_tile(crop, j + 1, (0, 255, 120)))
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def _call(url, key, body, timeout=45):
    """POST one chat/completions body; returns parsed JSON or {'error': ...}."""
    fd, pf = tempfile.mkstemp(suffix=".json", prefix="cosgroq-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        out = subprocess.run(
            ["curl", "-s", "--max-time", str(timeout), url,
             "-H", "Authorization: Bearer " + key,
             "-H", "Content-Type: application/json",
             "--data-binary", "@" + pf],
            capture_output=True, text=True).stdout
        try:
            return json.loads(out)
        except Exception:
            return {"error": {"message": "bad-json: " + out[:80]}}
    finally:
        try:
            os.unlink(pf)
        except Exception:
            pass


def _ask(sheet, n):
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return None
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    messages = [
        {"role": "system", "content": "Precise visual matcher. Be brief."},
        {"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": uri}}]}]

    for key in GROQ_KEYS:
        body = {"model": GROQ_MODEL, "temperature": 0, "max_completion_tokens": 450,
                "reasoning_effort": "none", "messages": messages}
        j = None
        for attempt in range(3):
            j = _call(GROQ_URL, key, body)
            if "error" not in j:
                break
            msg = str(j.get("error"))[:160]
            try:
                with open(os.path.expanduser("~/.cosmos_groq.err"), "a") as ef:
                    ef.write("%s groq attempt=%d %s\n" % (time.strftime("%H:%M:%S"), attempt + 1, msg))
            except Exception:
                pass
            if "429" not in msg and "rate" not in msg.lower():
                break
            time.sleep(3 + 2 * attempt)
        if j and "error" not in j:
            m = j["choices"][0]["message"]
            txt = (m.get("content") or "") + "\n" + (m.get("reasoning") or "")
            picks = _parse(txt, n)
            if picks:
                return picks, txt[-80:], "groq"

    if SUBQ_KEY:
        body = {"model": SUBQ_MODEL, "temperature": 1, "max_tokens": int(os.environ.get("SUBQ_MAX_TOKENS", "3000")),
                "reasoning_effort": "low", "messages": messages}
        j = _call(SUBQ_URL, SUBQ_KEY, body, timeout=150)
        if "error" not in j:
            m = j["choices"][0]["message"]
            txt = (m.get("content") or "") + "\n" + (m.get("reasoning") or "")
            picks = _parse(txt, n)
            if picks:
                return picks, txt[-80:], "subq"
        else:
            try:
                with open(os.path.expanduser("~/.cosmos_groq.err"), "a") as ef:
                    ef.write("%s subq %s\n" % (time.strftime("%H:%M:%S"), str(j.get("error"))[:160]))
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


def solve(img_b64):
    t0 = time.time()
    img = cv._decode(img_b64)
    if img is None:
        return None
    refs = _ref_crops(img)
    cands = cv._candidates(img)
    if not refs or len(cands) < 3:
        return None
    objs = _object_crops(img, cands)
    keep = [i for i, c in enumerate(objs) if c is not None and c.size]
    if len(keep) < 3:
        return None
    cands = [cands[i] for i in keep]
    objs = [objs[i] for i in keep]

    sheet = _sheet(refs, objs)
    ans = _ask(sheet, len(cands))
    if not ans:
        return None
    picks, raw, provider = ans
    chosen = [cands[n - 1] for n in picks]
    pts = [[int(round(d["cx"])), int(round(d["cy"]))] for d in chosen]
    return {"ok": True, "pts": pts, "method": provider, "votes": 1, "reqs": 1,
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
