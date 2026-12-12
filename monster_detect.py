#!/usr/bin/env python3
"""MonsterCaptcha object detection + numbered montage (cosmos-style).

The new captcha places monsters freely, so fixed 4x2 cell centres are
unreliable. Detect the monsters as saturated blobs, merge fragments, sort in
reading order and number them. Points come from the real centroids.
"""
import base64

import cv2
import numpy as np


def _decode(b64):
    s = b64 or ""
    if s.strip().lower().startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return cv2.imdecode(np.frombuffer(base64.b64decode(s), np.uint8), cv2.IMREAD_COLOR)


def _encode(img, fmt=".jpg", q=92):
    if fmt == ".png":
        ok, buf = cv2.imencode(".png", img)
    else:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode() if ok else None


def detect(img_b64):
    """Return [{cx,cy,area,box,crop_b64}] sorted in reading order."""
    im = _decode(img_b64)
    if im is None:
        return []
    h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 700:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 18 or bh < 18 or bw > w * 0.6 or bh > h * 0.75:
            continue
        mo = cv2.moments(c)
        if not mo["m00"]:
            continue
        sub = hsv[y:y + bh, x:x + bw]
        if float((sub[:, :, 2] < 100).mean()) <= 0.003:
            continue  # flat background blob: no dark outline/eye at all
        raw.append({"cx": mo["m10"] / mo["m00"], "cy": mo["m01"] / mo["m00"],
                    "area": a, "box": (x, y, bw, bh)})
    raw.sort(key=lambda d: -d["area"])
    keep = []
    for d in raw:  # merge fragments of the same monster
        if all((d["cx"] - k["cx"]) ** 2 + (d["cy"] - k["cy"]) ** 2 > 55 ** 2 for k in keep):
            keep.append(d)
    if len(keep) < 3 or len(keep) > 12:
        return []
    # reading order: cluster rows by y gap, then left to right
    keep.sort(key=lambda d: d["cy"])
    rows, cur = [], [keep[0]]
    for d in keep[1:]:
        if d["cy"] - cur[-1]["cy"] > 70:
            rows.append(cur)
            cur = [d]
        else:
            cur.append(d)
    rows.append(cur)
    objs = []
    for row in rows:
        for d in sorted(row, key=lambda d: d["cx"]):
            x, y, bw, bh = d["box"]
            p = 4
            crop = im[max(0, y - p):min(h, y + bh + p), max(0, x - p):min(w, x + bw + p)]
            d["crop_b64"] = _encode(crop)
            objs.append(d)
    return objs


def montage_b64(objs, tile=150, fill=0.82):
    if not objs:
        return None
    cols = 4
    rows = (len(objs) + cols - 1) // cols
    sheet = np.full((rows * tile, cols * tile, 3), 18, np.uint8)
    for i, d in enumerate(objs):
        im = _decode(d["crop_b64"])
        if im is None:
            continue
        h, w = im.shape[:2]
        s = fill * tile / max(w, h, 1)
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        res = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        x0 = c * tile + (tile - nw) // 2
        y0 = r * tile + (tile - nh) // 2
        sheet[y0:y0 + nh, x0:x0 + nw] = res
        cv2.rectangle(sheet, (c * tile, r * tile), ((c + 1) * tile - 1, (r + 1) * tile - 1),
                      (90, 90, 110), 1)
        cv2.putText(sheet, str(i), (c * tile + 4, r * tile + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 120), 2)
    return _encode(sheet)
