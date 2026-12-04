import sys, json, base64, subprocess, tempfile, os, re, io, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("BANSOS_URL", "https://bansos.gratis/v1/chat/completions")


def _envfile(name):
    for p in ("/tmp/mc/bansos.env", "/home/runner/bansos.env", os.path.expanduser("~/.bansos.env")):
        try:
            for ln in open(p):
                ln = ln.strip()
                if ln.startswith(name + "="):
                    return ln.split("=", 1)[1].strip()
        except Exception:
            pass
    return ""


MODEL = (_envfile("BANSOS_MODEL") or os.environ.get("BANSOS_MODEL")
         or (os.environ.get("BANSOS_MODELS", "").split(",")[0].strip())
         or "qwen4-max")

_ENSEMBLE = (os.environ.get("BANSOS_MODELS")
             or "qwen4-max,kimi-k3.1-pro,claude-fable-5.2")
MODELS = []
for _m in [MODEL] + [x.strip() for x in _ENSEMBLE.split(",") if x.strip()]:
    if _m and _m not in MODELS:
        MODELS.append(_m)
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"

W, H = 450, 280
CENTERS = [(int((c + 0.5) * W / 4), int((r + 0.5) * H / 2)) for r in range(2) for c in range(4)]


def load_key():
    k = (os.environ.get("BANSOS_KEY") or "").strip()
    if k:
        return k
    for p in ("/tmp/mc/bansos.env", "/home/runner/bansos.env", os.path.expanduser("~/.bansos.env")):
        try:
            for ln in open(p):
                ln = ln.strip()
                if ln.startswith("BANSOS_KEY="):
                    return ln.split("=", 1)[1].strip()
        except Exception:
            pass
    return ""


def parse_task(prompt):
    t = re.sub(r"\s+", " ", (prompt or "").lower()).strip()
    parts = tuple(p for p in ("arms", "legs", "wings") if p in t)
    eye = re.search(r"\bwith\s+(\d+)\s+eyes?\b", t)
    eye_count = int(eye.group(1)) if eye else None
    if "twin" in t or "identical" in t or "same parts" in t:
        task = "twins"
    elif "missing" in t:
        task = "missing"
    elif "extra part" in t or "part added" in t:
        task = "extra"
    elif "no wing" in t or "without wing" in t:
        task = "no_wings"
    elif "no leg" in t or "without leg" in t:
        task = "no_legs"
    elif "no arm" in t or "without arm" in t:
        task = "no_arms"
    elif "same wing" in t:
        task = "same_wings"
    elif len(parts) >= 1:
        task = "parts"
    elif "eye" in t:
        task = "eyes"
    elif "stripe" in t:
        task = "stripes"
    elif "upside" in t or "on their head" in t or "on its head" in t:
        task = "upside"
    elif "lying" in t or "on their side" in t or "on its side" in t:
        task = "lying"
    elif ("biggest" in t or "largest" in t) and ("smallest" in t or "tiniest" in t):
        task = "biggest_smallest"
    elif "biggest" in t or "largest" in t:
        task = "biggest"
    elif "smallest" in t or "tiniest" in t:
        task = "smallest"
    elif "different body" in t:
        task = "different_body"
    else:
        task = "unknown"
    return task, eye_count


def montage_b64(scene_b64, scale=2.6):
    from PIL import Image, ImageDraw, ImageFont
    raw = base64.b64decode(scene_b64)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    Wc, Hc = im.size
    cw, ch = Wc // 4, Hc // 2
    cwid, chgt = int(cw * scale), int(ch * scale)
    pad = 8
    M = Image.new("RGB", (4 * cwid + 5 * pad, 2 * chgt + 3 * pad), (245, 245, 245))
    try:
        f = ImageFont.load_default(size=34)
    except Exception:
        f = ImageFont.load_default()
    d = ImageDraw.Draw(M)
    for r in range(2):
        for c in range(4):
            idx = c + 4 * r
            cell = im.crop((c * cw, r * ch, (c + 1) * cw, (r + 1) * ch)).resize((cwid, chgt), Image.LANCZOS)
            x = pad + c * (cwid + pad)
            y = pad + r * (chgt + pad)
            M.paste(cell, (x, y))
            d.rectangle([x, y, x + 30, y + 30], fill=(0, 0, 0))
            d.text((x + 6, y - 2), str(idx), fill=(255, 255, 0), font=f)
    b = io.BytesIO(); M.save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def ref_uri(ref_b64):
    if not ref_b64:
        return None
    mime = "image/jpeg" if ref_b64.startswith("/9j/") else "image/png"
    return "data:%s;base64,%s" % (mime, ref_b64)


def call(key, images_b64, prompt, max_tokens=1400, model=None):
    content = [{"type": "text", "text": prompt}]
    for b in images_b64:
        content.append({"type": "image_url", "image_url": {"url": b}})
    body = {"model": model or MODEL, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    fd, tmp = tempfile.mkstemp(suffix=".json", prefix="crow-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        out = subprocess.run(["curl", "-sS", "--max-time", "115", "-X", "POST", URL,
            "-H", "Authorization: Bearer " + key, "-H", "Content-Type: application/json",
            "-H", "User-Agent: " + UA, "--data-binary", "@" + tmp],
            capture_output=True, text=True).stdout
    finally:
        try:
            os.unlink(tmp)
        except Exception:
            pass
    try:
        j = json.loads(out)
    except Exception:
        raise RuntimeError("bad-json: " + (out or "")[:160])
    c = j.get("choices", [{}])[0].get("message", {}).get("content", "")
    if isinstance(c, list):
        c = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
    return str(c)


def p_cells(text):
    text = text or ""
    ms = re.findall(r'"cells"\s*:\s*\[([^\]]*)\]', text)
    if ms:
        cs = [int(x) for x in re.findall(r"\d+", ms[-1]) if 0 <= int(x) <= 7]
    else:
        mb = re.findall(r"\[\s*([0-7])\s*,\s*([0-7])\s*\]", text)
        cs = [int(mb[-1][0]), int(mb[-1][1])] if mb else []
    out = []
    for c in cs:
        if c not in out:
            out.append(c)
    return out[:2]


def p_list8(text, key):
    m = re.search(r'"%s"\s*:\s*\[([^\]]*)\]' % key, text or "")
    if not m:
        return None
    toks = re.split(r"[,\s]+", m.group(1).strip())
    vals = []
    for t in toks:
        t = t.strip().strip('"')
        if re.fullmatch(r"\d+", t):
            vals.append(int(t))
        elif t:
            vals.append(t)
    return vals if len(vals) == 8 else None


def cells_to_pts(cells):
    return [list(CENTERS[c]) for c in cells]


def finish(cells, task):
    cells = sorted(set(cells))[:2]
    if len(cells) < 2:
        return None
    pts = cells_to_pts(cells)
    return {"ok": True, "cells": cells, "points": pts,
            "answer": ";".join("%d,%d" % (x, y) for x, y in pts),
            "task": task, "method": "ai-bansos", "raw": ""}


def _q(imgs, prompt, key, keyname, mt=1400, tries=3):
    last = ""
    for i in range(tries):
        if i:
            time.sleep(0.6)
        try:
            txt = call(key, imgs, prompt, mt)
        except Exception:
            continue
        last = txt
        if not (txt or "").strip():
            continue
        val = p_list8(txt, keyname)
        if val is not None:
            return val, txt
    return None, last


def _direct(imgs, base, prompt, key, tries=3):
    p = base + ('Choose EXACTLY 2 cell numbers that satisfy the task. '
                'No explanation. Reply ONLY: {"cells":[a,b]}')
    last = ""
    for i in range(tries):
        if i:
            time.sleep(0.6)
        try:
            txt = call(key, imgs, p, 1400)
        except Exception:
            continue
        last = txt
        cs = p_cells(txt)
        if cs and len(set(cs)) >= 2:
            return cs, txt
    return [], last


def _data_uri(b64, default="jpeg"):
    if b64.startswith("/9j/"):
        mime = "jpeg"
    elif b64.startswith("iVBOR"):
        mime = "png"
    elif b64.startswith("UklGR"):
        mime = "webp"
    else:
        mime = default
    return "data:image/%s;base64,%s" % (mime, b64)


def _is_order3(prompt, ref_b64):
    t = (prompt or "").lower()
    if "in order" in t or "these 3" in t or "3 shapes" in t:
        return True
    return bool(ref_b64) and not t.strip()


ORDER3_PROMPT = (
    "Image 1 is the SCENE (450x280 px). Image 2 shows THREE reference silhouettes "
    "labelled 1, 2, 3 from left to right. The references are drawn in 3D with edges/"
    "shading; match by SHAPE ONLY, ignore colour, tilt and rotation. In Image 1 find "
    "the shape matching reference 1, then the shape matching reference 2, then the "
    "shape matching reference 3. Return the CENTER pixel of each matching shape in "
    "Image 1's 450x280 coordinate space, IN THAT ORDER. Each point must land on a "
    "distinct shape. Reply ONLY JSON: {\"pts\":[[x1,y1],[x2,y2],[x3,y3]]}"
)


def _parse3(text):
    t = text or ""
    pts = None
    m = re.search(r'\{[^{}]*"pts"[^{}]*\}', t, re.S)
    if m:
        try:
            pts = json.loads(m.group(0))["pts"]
        except Exception:
            pass
    if not pts:
        m = re.findall(r"\[\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*"
                       r"(?:,\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*){2}\]", t, re.S)
        if m:
            try:
                pts = json.loads(m[-1])
            except Exception:
                pass
    if not pts:
        cand = []
        for a, b in re.findall(r"\[\s*(-?\d{1,3})\s*,\s*(-?\d{1,3})\s*\]", t):
            x, y = int(a), int(b)
            if 0 <= x <= 449 and 0 <= y <= 279:
                cand.append([x, y])
        pts = cand[:3] if len(cand) >= 3 else None
    if not pts or len(pts) != 3:
        return None
    out = [[max(0, min(449, int(round(p[0])))), max(0, min(279, int(round(p[1]))))]
           for p in pts]
    if len({tuple(p) for p in out}) < 3:
        return None
    return out


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _consensus3(results):
    if len(results) < 2:
        return None
    final = []
    for i in range(3):
        ps = [r[i] for r in results]
        best, bestcnt = None, 0
        for a in ps:
            grp = [b for b in ps if _dist(a, b) <= 30]
            if len(grp) > bestcnt:
                bestcnt, best = len(grp), grp
        if bestcnt < 2 or not best:
            return None
        final.append([int(round(sum(p[0] for p in best) / len(best))),
                      int(round(sum(p[1] for p in best) / len(best)))])
    if len({tuple(p) for p in final}) < 3:
        return None
    return final


def _ask_order3(model, imgs, key):
    try:
        return call(key, imgs, ORDER3_PROMPT, 500, model=model)
    except Exception:
        return ""


def solve_order3(scene_b64, ref_b64, key):
    imgs = [_data_uri(scene_b64), _data_uri(ref_b64)]
    results = []
    raws = {}
    with ThreadPoolExecutor(max_workers=max(1, len(MODELS))) as ex:
        futs = {m: ex.submit(_ask_order3, m, imgs, key) for m in MODELS}
        for m, f in futs.items():
            try:
                txt = f.result(timeout=115)
            except Exception:
                txt = ""
            raws[m] = (txt or "")[-120:]
            pts = _parse3(txt)
            if pts:
                results.append(pts)
    final = _consensus3(results)
    if not final and len(results) == 1:
        final = results[0]
    if not final:
        return None
    return {"ok": True, "points": final,
            "answer": ";".join("%d,%d" % (x, y) for x, y in final),
            "task": "order3", "method": "ai-bansos",
            "votes": len(results), "reqs": len(MODELS), "raws": raws}


def solve(scene_b64, ref_b64, prompt, key):
    if _is_order3(prompt, ref_b64):
        r = solve_order3(scene_b64, ref_b64, key)
        return r
    task, eye_n = parse_task(prompt)
    mont = montage_b64(scene_b64)
    imgs = ["data:image/jpeg;base64," + mont]
    ru = ref_uri(ref_b64)
    if ru:
        imgs.append(ru)
    base = ("Image 1 is a montage of 8 monster cells; each cell has a big yellow number 0-7 at its top-left "
            "(top row 0 1 2 3, bottom row 4 5 6 7). Image 2 is the reference.\nTask: " + (prompt or "") + "\n")

    if task == "eyes" and eye_n is not None:
        p = base + ('Count white eyeballs in each cell. Reply ONLY {"counts":[c0,c1,c2,c3,c4,c5,c6,c7]} (integers).')
        counts, txt = _q(imgs, p, key, "counts")
        if counts and all(isinstance(x, int) for x in counts):
            exact = [i for i, c in enumerate(counts) if c == eye_n]
            cells = exact if len(exact) >= 2 else sorted(range(8), key=lambda i: (abs(counts[i] - eye_n), i))
            r = finish(cells[:2], task)
            if r:
                r["raw"] = "counts=%s" % counts
                return r
        cells, txt = _direct(imgs, base, prompt, key)
        r = finish(cells, task)
        if r:
            r["raw"] = (txt or "")[-300:]
            return r

    if task == "different_body":
        p = base + ("Most monsters share ONE body shape; exactly 2 differ. For each cell write 'round' if the body "
                    "is roughly as wide as tall else 'oval'. Reply ONLY {\"shape\":[8 values]}.")
        shapes, txt = _q(imgs, p, key, "shape")
        if shapes and all(isinstance(s, str) for s in shapes):
            shapes = [s.lower() for s in shapes]
            cnt = Counter(shapes)
            if len(cnt) >= 2:
                (mino, _) = cnt.most_common()[-1]
                cells = [i for i, s in enumerate(shapes) if s == mino]
                if len(cells) >= 2:
                    r = finish(cells[:2], task)
                    if r:
                        r["raw"] = "shape=%s" % shapes
                        return r
        cells, txt = _direct(imgs, base, prompt, key)
        r = finish(cells, task)
        if r:
            r["raw"] = (txt or "")[-300:]
            return r

    cells, txt = _direct(imgs, base, prompt, key)
    r = finish(cells, task)
    if r:
        r["raw"] = (txt or "")[-300:]
        return r
    return None


if __name__ == "__main__":
    d = json.loads(sys.stdin.read())
    task = parse_task(d.get("prompt", ""))[0]
    try:
        key = load_key()
        if not key:
            raise RuntimeError("missing-bansos-key")
        r = solve(d.get("image", ""), d.get("ref", ""), d.get("prompt", ""), key)
        if not r:
            raise RuntimeError("no-2-cells")
        print(json.dumps(r))
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)[:200], "points": [], "answer": "",
                          "task": task, "method": "ai-bansos"}))
