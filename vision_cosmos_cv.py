#!/usr/bin/env python3
"""Cosmos solver, pure OpenCV (no AI). Shape matching via Hu moments.

Input : base64 JPEG (320x380). Top strip = 3 white reference silhouettes.
Scene : glowing objects; pick the object whose silhouette matches each ref.
Output: {"ok":true,"pts":[[x,y],...],"method":"hu","ms":N,"scores":[...]}
Returns None (caller falls back to the VLM ensemble) when detection is weak.
"""
import base64
import time

import cv2
import numpy as np


def _decode(img_b64):
    buf = np.frombuffer(base64.b64decode(img_b64), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _ref_contours(img):
    """Three white silhouettes in the fixed top-strip boxes, ordered 1,2,3."""
    h, w = img.shape[:2]
    boxes = ((0.125, 0.02, 0.41, 0.155),   # icon 1
             (0.42, 0.02, 0.67, 0.155),    # icon 2
             (0.68, 0.02, 0.945, 0.155))   # icon 3
    refs = []
    for x0, y0, x1, y1 in boxes:
        crop = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        if crop.size == 0:
            return None
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(g, 175, 255, cv2.THRESH_BINARY)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        refs.append(max(cs, key=cv2.contourArea))
    return refs


def _candidates(img):
    """Glowing scene objects: local-contrast blobs below the strip."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 12))
    _, th = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    th[:60, :] = 0
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 150:
            continue
        m = cv2.moments(c)
        if not m["m00"]:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        out.append({"cx": m["m10"] / m["m00"], "cy": m["m01"] / m["m00"],
                    "x": x, "y": y, "w": bw, "h": bh, "area": a})
    out.sort(key=lambda d: -d["area"])
    # drop near-duplicates (keep the larger blob)
    keep = []
    for d in out:
        if all((d["cx"] - k["cx"]) ** 2 + (d["cy"] - k["cy"]) ** 2 > 12 ** 2 for k in keep):
            keep.append(d)
    return keep


def _core(img, d):
    pad = 6
    h, w = img.shape[:2]
    crop = img[max(0, d["y"] - pad):min(h, d["y"] + d["h"] + pad),
               max(0, d["x"] - pad):min(w, d["x"] + d["w"] + pad)]
    if crop.size == 0:
        return None
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cs, key=cv2.contourArea) if cs else None


def solve(img_b64):
    t0 = time.time()
    img = _decode(img_b64)
    if img is None:
        return None
    refs = _ref_contours(img)
    if not refs:
        return None
    cands = _candidates(img)
    if len(cands) < 3:
        return None
    for d in cands:
        c = _core(img, d)
        d["contour"] = c
        d["scores"] = []
        if c is not None:
            d["scores"] = [cv2.matchShapes(r, c, cv2.CONTOURS_MATCH_I1, 0) for r in refs]

    picks, scores = [], []
    used = set()
    for ri in range(3):
        ranked = sorted([(d["scores"][ri], i) for i, d in enumerate(cands)
                         if d["scores"] and i not in used], key=lambda t: t[0])
        if not ranked:
            return None
        best_score, best_i = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else 9.9
        # confidence gate: absolute + margin (ambiguous -> let the VLM decide)
        if best_score > 0.45 or (second < 9.9 and second - best_score < 0.05):
            return None
        used.add(best_i)
        picks.append([int(round(cands[best_i]["cx"])), int(round(cands[best_i]["cy"]))])
        scores.append(round(float(best_score), 3))

    if len({tuple(p) for p in picks}) != 3:
        return None
    return {"ok": True, "pts": picks, "method": "hu", "votes": 3, "reqs": 3,
            "scores": scores, "ms": int((time.time() - t0) * 1000)}
