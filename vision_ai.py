import sys, json, base64, subprocess, tempfile, os, re, io, time
from collections import Counter

URL = os.environ.get("CROWLLM_URL", "https://crowllm.com/v1/chat/completions")


def _envfile(name):
    for p in ("/tmp/mc/crowllm.env", "/home/runner/crowllm.env", os.path.expanduser("~/.crowllm.env")):
        try:
            for ln in open(p):
                ln = ln.strip()
                if ln.startswith(name + "="):
                    return ln.split("=", 1)[1].strip()
        except Exception:
            pass
    return ""


MODEL = _envfile("CROWLLM_MODEL") or os.environ.get("CROWLLM_MODEL") or "nemotron-3.5-super-vl-120b-a12b:free"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"

W, H = 450, 280
CENTERS = [(int((c + 0.5) * W / 4), int((r + 0.5) * H / 2)) for r in range(2) for c in range(4)]


def load_key():
    k = (os.environ.get("CROWLLM_KEY") or "").strip()
    if k:
        return k
    for p in ("/tmp/mc/crowllm.env", "/home/runner/crowllm.env", os.path.expanduser("~/.crowllm.env")):
        try:
            for ln in open(p):
                ln = ln.strip()
                if ln.startswith("CROWLLM_KEY="):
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


def call(key, images_b64, prompt, max_tokens=1400):
    content = [{"type": "text", "text": prompt}]
    for b in images_b64:
        content.append({"type": "image_url", "image_url": {"url": b}})
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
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
    m = re.search(r'"cells"\s*:\s*\[([^\]]*)\]', text or "")
    if m:
        cs = [int(x) for x in re.findall(r"\d+", m.group(1)) if 0 <= int(x) <= 7]
    else:
        cs = [int(x) for x in re.findall(r"\b([0-7])\b", text or "")]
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
            "task": task, "method": "ai-crowllm", "raw": ""}


def solve(scene_b64, ref_b64, prompt, key):
    task, eye_n = parse_task(prompt)
    mont = montage_b64(scene_b64)
    imgs = ["data:image/jpeg;base64," + mont]
    ru = ref_uri(ref_b64)
    if ru:
        imgs.append(ru)

    base = ("Image 1 is a labeled montage of a captcha: 8 monster cells, big yellow number 0-7 "
            "at each cell's top-left (top row 0 1 2 3, bottom row 4 5 6 7). Image 2 (if present) is a reference. "
            "Instruction: " + (prompt or "") + "\n")

    # ---- EYES: count per cell, pick cells == target ----
    if task == "eyes" and eye_n is not None:
        p = base + ("Count the EYES (white eyeballs) on each monster carefully. "
                    "Reply ONLY JSON: {\"counts\":[c0,c1,c2,c3,c4,c5,c6,c7]} with an integer per cell.")
        txt = call(key, imgs, p)
        counts = p_list8(txt, "counts")
        if counts and all(isinstance(x, int) for x in counts):
            exact = [i for i, c in enumerate(counts) if c == eye_n]
            if len(exact) >= 2:
                r = finish(exact[:2], task); r["raw"] = "counts=%s" % counts
                return r
            order = sorted(range(8), key=lambda i: (abs(counts[i] - eye_n), i))
            r = finish(order[:2], task)
            if r:
                r["raw"] = "counts=%s(no exact pair)" % counts
                return r
        cs = p_cells(txt)
        r = finish(cs, task)
        if r:
            r["raw"] = txt[:300]
            return r

    # ---- DIFFERENT BODY: classify body per cell, pick minority ----
    if task == "different_body":
        p = base + ("Most monsters share ONE body shape; exactly 2 have a clearly DIFFERENT body shape "
                    "(e.g. round/squat/wide vs tall/oval). For each cell output a body class: "
                    "'round' if the body is roughly as wide as tall (squat/blobby), else 'oval' if clearly taller than wide. "
                    "Reply ONLY JSON: {\"shape\":[\"oval\",\"round\",... 8 total ...]}.")
        txt = call(key, imgs, p)
        shapes = p_list8(txt, "shape")
        if shapes and all(isinstance(s, str) for s in shapes):
            shapes = [s.lower() for s in shapes]
            cnt = Counter(shapes)
            if len(cnt) == 2:
                (maj, _), (mino, mn) = cnt.most_common()
                if mn == 2:
                    cells = [i for i, s in enumerate(shapes) if s == mino]
                    r = finish(cells, task); r["raw"] = "shape=%s" % shapes
                    return r
            if len(cnt) >= 2:
                (maj, _), (mino, mn) = cnt.most_common()
                cells = [i for i, s in enumerate(shapes) if s == mino]
                if len(cells) >= 2:
                    r = finish(cells[:2], task); r["raw"] = "shape=%s" % shapes
                    return r
        cs = p_cells(txt)
        r = finish(cs, task)
        if r:
            r["raw"] = txt[:300]
            return r

    # ---- GENERIC: describe briefly then pick 2 ----
    p = base + ("Think cell by cell (eyes, body shape, parts). Then choose EXACTLY 2 cells that best match. "
                'Reply ONLY final JSON: {"cells":[a,b]}')
    txt = call(key, imgs, p)
    cs = p_cells(txt)
    r = finish(cs, task)
    if r:
        r["raw"] = txt[-300:]
        return r
    # last retry: ultra-strict
    p2 = base + 'Answer now with ONLY JSON {"cells":[a,b]}, exactly two different numbers 0-7.'
    txt2 = call(key, imgs, p2, max_tokens=400)
    r = finish(p_cells(txt2), task)
    if r:
        r["raw"] = txt2[:300]
        return r
    return None


if __name__ == "__main__":
    d = json.loads(sys.stdin.read())
    task = parse_task(d.get("prompt", ""))[0]
    try:
        key = load_key()
        if not key:
            raise RuntimeError("missing-crowllm-key")
        r = solve(d.get("image", ""), d.get("ref", ""), d.get("prompt", ""), key)
        if not r:
            raise RuntimeError("no-2-cells")
        print(json.dumps(r))
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)[:200], "points": [], "answer": "",
                          "task": task, "method": "ai-crowllm"}))
