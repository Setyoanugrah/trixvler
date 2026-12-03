import sys, json, base64, urllib.request, os, time

import cv2
import numpy as np

URL = os.environ.get("HCN_URL", "https://api.hcnsec.cn/v1/chat/completions")
KEY = os.environ.get("HCN_KEY", "")
MODEL = os.environ.get("HCN_MODEL", "MiniMax-M3.1-Flash")
REQS = 0
W, H = 320, 380


def log(*a):
    print(*a, file=sys.stderr)


def detect(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), 12)
    diff = np.abs(g - bg)
    m = (diff > 25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(m)
    cands = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        x, y = int(cent[i][0]), int(cent[i][1])
        if a >= 150 and 62 <= y <= H - 4 and 6 <= x <= W - 6:
            cands.append((x, y, int(a)))
    cands.sort(key=lambda t: -t[2])
    uniq = []
    for c in cands:
        if all((c[0] - u[0]) ** 2 + (c[1] - u[1]) ** 2 > 22 * 22 for u in uniq):
            uniq.append(c)
    uniq = uniq[:12]
    uniq.sort(key=lambda t: (t[1] // 45, t[0]))
    return uniq


def crop(im, x, y, half):
    x0, y0 = max(0, x - half), max(0, y - half)
    x1, y1 = min(W, x + half), min(H, y + half)
    c = im[y0:y1, x0:x1]
    return cv2.resize(c, (96, 96), interpolation=cv2.INTER_NEAREST)


def build_montage(im, cands):
    refs = [im[8:58, 30:95], im[8:58, 130:195], im[8:58, 230:295]]
    cells = []
    for i, r in enumerate(refs):
        cells.append(("R%d" % (i + 1), cv2.resize(r, (96, 96), interpolation=cv2.INTER_NEAREST), (0, 255, 0)))
    for idx, (x, y, a) in enumerate(cands):
        cells.append(("%d" % idx, crop(im, x, y, 32), (255, 255, 0)))
    cols = 4
    cw = ch = 96
    pad = 26
    rows = (len(cells) + cols - 1) // cols
    canvas = np.full((rows * (ch + pad) + 8, cols * cw + 8, 3), 20, np.uint8)
    for i, (name, c, col) in enumerate(cells):
        r = i // cols
        cc = i % cols
        yy = 8 + r * (ch + pad)
        xx = 8 + cc * cw
        cv2.putText(canvas, name, (xx + 3, yy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        canvas[yy + pad:yy + pad + ch, xx:xx + cw] = c
    return canvas


CHAIN = [
    ("DeepSeek-V4.1-Flash", 400, 35, 2),
    ("MiniMax-M3.1-Flash", 2000, 60, 1),
]


def _post(model, b64, max_tokens, timeout):
    global REQS
    REQS += 1
    prompt = (
        "TOP ROW = 3 reference icons R1,R2,R3. BELOW = numbered candidate sprites. "
        "For each reference, give the candidate number with the same SHAPE "
        "(ignore color; may be rotated). "
        'Output only {"map":[a,b,c]} for R1,R2,R3.'
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
        ]}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    t = time.time()
    j = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    ch = j.get("choices", [{}])[0]
    msg = ch.get("message", {}) or {}
    txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or msg.get("reasoning_content") or "")
    log("ai %s %.1fs finish=%s content=%r" % (model, time.time() - t, ch.get("finish_reason"), (msg.get("content") or "")[:120]))
    return txt


def parse_map(txt, n):
    import re
    best = None
    for m in re.finditer(r'\{[^{}]*"map"\s*:\s*\[([^\]]*)\][^{}]*\}', txt):
        nums = [int(x) for x in re.findall(r'\d+', m.group(1))]
        if len(nums) == 3 and all(0 <= v < n for v in nums):
            best = nums
    return best


def solve_img(im):
    global REQS
    REQS = 0
    if im is None:
        return {"ok": False, "error": "read-fail"}
    if im.shape[1] != W or im.shape[0] != H:
        im = cv2.resize(im, (W, H))
    cands = detect(im)
    if len(cands) < 3:
        return {"ok": False, "error": "too-few-objects", "n": len(cands)}
    mont = build_montage(im, cands)
    b64 = base64.b64encode(cv2.imencode(".jpg", mont, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()
    mp = None
    for model, mt, to, tries in CHAIN:
        for _ in range(tries):
            try:
                txt = _post(model, b64, mt, to)
                mp = parse_map(txt, len(cands))
                if mp:
                    break
            except Exception as e:
                log("chain %s err %s" % (model, str(e)[:90]))
                time.sleep(1.5)
        if mp:
            break
    if not mp:
        return {"ok": False, "error": "no-map", "n": len(cands)}
    pts = [[cands[i][0], cands[i][1]] for i in mp]
    return {"ok": True, "pts": pts, "map": mp, "cands": [[c[0], c[1], c[2]] for c in cands], "method": "vlm", "reqs": REQS}


def solve(path):
    return solve_img(cv2.imread(path))


if __name__ == "__main__":
    out = solve(sys.argv[1] if len(sys.argv) > 1 else "/tmp/chal.jpg")
    print(json.dumps(out))
