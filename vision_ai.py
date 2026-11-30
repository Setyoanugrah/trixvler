import sys, json, base64, subprocess, tempfile, os, re, io
from collections import Counter

URL = os.environ.get("CROWLLM_URL", "https://crowllm.com/v1/chat/completions")
MODEL = os.environ.get("CROWLLM_MODEL", "hy4-flash:free")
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
    parts = tuple(p for p in ("arms", "legs", "wings") if re.search(r"\b" + p + r"\b", t))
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
    return task, eye_count, parts


def montage_b64(scene_b64, scale=2.6):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(io.BytesIO(base64.b64decode(scene_b64))).convert("RGB")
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


def call(key, images_b64, prompt, max_tokens=2600, temperature=0.0):
    content = [{"type": "text", "text": prompt}]
    for b in images_b64:
        content.append({"type": "image_url", "image_url": {"url": b}})
    body = {"model": MODEL, "temperature": temperature, "max_tokens": max_tokens,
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
    msg = j.get("choices", [{}])[0].get("message", {}) or {}
    c = msg.get("content", "")
    if isinstance(c, list):
        c = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
    c = str(c)
    if "{" not in c:
        rsn = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if rsn:
            c = c + "\n" + str(rsn)
    return c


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
    m = re.search(r'"%s"\s*:\s*\[([^\]]*)\]' % re.escape(key), text or "")
    if not m:
        return None
    toks = [t.strip().strip('"') for t in re.split(r"[,\s]+", m.group(1).strip()) if t.strip()]
    vals = []
    for t in toks:
        if re.fullmatch(r"-?\d+", t):
            vals.append(int(t))
        else:
            vals.append(t.lower())
    return vals if len(vals) == 8 else None


def _one8(key, imgs, prompt, keyname, numeric, mt=2600, temp=0.3):
    txt = call(key, imgs, prompt, mt, temp)
    v = p_list8(txt, keyname)
    if v is not None and numeric and not all(isinstance(x, int) for x in v):
        v = None
    return v, txt


def vote8(key, imgs, prompt, keyname, numeric, n=1):
    vals = []
    last = ""
    import time as _t
    for _i in range(n):
        if _i:
            _t.sleep(0.8)
        try:
            v, txt = _one8(key, imgs, prompt, keyname, numeric)
        except Exception:
            continue
        last = txt
        if v is not None:
            vals.append(v)
    if not vals:
        return None, last
    agg = []
    for i in range(8):
        col = [v[i] for v in vals if i < len(v)]
        if not col:
            agg.append(None)
        elif numeric:
            nums = sorted(x for x in col if isinstance(x, int))
            agg.append(nums[len(nums) // 2] if nums else None)
        else:
            ss = [x for x in col if isinstance(x, str)]
            agg.append(Counter(ss).most_common(1)[0][0] if ss else None)
    return agg, last


def sample_first(key, imgs, prompt, keyname, numeric, tries=2, mt=2600):
    last = ""
    import time as _t
    for i in range(tries):
        if i:
            _t.sleep(0.6)
        try:
            v, txt = _one8(key, imgs, prompt, keyname, numeric, mt=mt)
        except Exception:
            continue
        last = txt
        if v is not None:
            return v, txt
    return None, last


def cells_to_pts(cells):
    return [list(CENTERS[c]) for c in cells]


def finish(cells, task, note=""):
    cells = sorted(set(cells))[:2]
    if len(cells) < 2:
        return None
    pts = cells_to_pts(cells)
    return {"ok": True, "cells": cells, "points": pts,
            "answer": ";".join("%d,%d" % (x, y) for x, y in pts),
            "task": task, "method": "ai-crowllm", "raw": note[:300]}


def pick_two(cells8, want_true=True):
    if not cells8:
        return None
    sel = [i for i, v in enumerate(cells8) if (v == 1) == want_true]
    return sel if len(sel) >= 2 else None


def solve(scene_b64, ref_b64, prompt, key):
    task, eye_n, parts = parse_task(prompt)
    mont = montage_b64(scene_b64)
    imgs = ["data:image/jpeg;base64," + mont]
    ru = ref_uri(ref_b64)
    if ru:
        imgs.append(ru)
    base = ("Image 1 is a labeled montage of a captcha: 8 monster cells, big yellow number 0-7 "
            "at each cell's top-left (top row 0 1 2 3, bottom row 4 5 6 7). Image 2 (if present) is a reference. "
            "Instruction: " + (prompt or "") + "\n")

    def done(cells, note=""):
        return finish(cells, task, note)

    if task == "eyes" and eye_n is not None:
        p = base + ("Count the EYES (white eyeballs) on each monster carefully. "
                    'Reply ONLY JSON: {"counts":[c0,c1,c2,c3,c4,c5,c6,c7]} integers.')
        cs, txt = vote8(key, imgs, p, "counts", True, n=3)
        if cs and all(isinstance(x, int) for x in cs):
            exact = [i for i, c in enumerate(cs) if c == eye_n]
            if len(exact) >= 2:
                return done(exact, "vote_counts=%s" % cs)
            order = sorted(range(8), key=lambda i: (abs(cs[i] - eye_n), i))
            return done(order, "vote_counts=%s(approx)" % cs)
        return done(p_cells(txt), txt)

    if task == "different_body":
        p = base + ("Most monsters share ONE body shape; exactly 2 have a clearly DIFFERENT body. "
                    "For each cell output 'round' if the body is roughly as wide as tall (squat/blobby), else 'oval'. "
                    'Reply ONLY JSON: {"shape":["oval","round",... 8 values ...]}')
        sh, txt = vote8(key, imgs, p, "shape", False, n=3)
        if sh and all(isinstance(x, str) and x for x in sh):
            cnt = Counter(sh)
            if len(cnt) >= 2:
                (mino, _) = cnt.most_common()[-1]
                cells = [i for i, x in enumerate(sh) if x == mino]
                if len(cells) >= 2:
                    return done(cells, "vote_shape=%s" % sh)
        return done(p_cells(txt), txt)

    if task == "parts" and parts:
        cols = {}
        last = ""
        for pp in parts:
            p = base + ("For each cell answer 1 if the monster clearly has %s, else 0 (use the reference). "
                        'Reply ONLY JSON: {"flag":[0/1 x8]}' % pp)
            vals, txt = sample_first(key, imgs, p, "flag", True, tries=2)
            cols[pp] = vals
            last = txt
        if all(cols[pp] and all(isinstance(v, int) for v in cols[pp]) for pp in parts):
            cells = [i for i in range(8) if all(cols[pp][i] == 1 for pp in parts)]
            if len(cells) >= 2:
                return done(cells, "vote_parts=%s" % {pp: cols[pp] for pp in parts})
            score = [sum(cols[pp][i] for pp in parts) for i in range(8)]
            order = sorted(range(8), key=lambda i: (-score[i], i))
            return done(order, "vote_parts_approx=%s" % {pp: cols[pp] for pp in parts})
        return done(p_cells(last), last)

    attr = {
        "upside": ("is UPSIDE DOWN (head below the body / standing on its head)", True),
        "lying": ("is LYING ON ITS SIDE (body horizontal, not upright)", True),
        "stripes": ("has horizontal/diagonal STRIPES on the body", True),
        "no_wings": ("has WINGS", False),
        "no_legs": ("has LEGS", False),
        "no_arms": ("has ARMS", False),
    }
    if task in attr:
        desc, _wt = attr[task]
        p = base + ("For each cell answer 1 if the monster %s, else 0. "
                    'Reply ONLY JSON: {"flag":[0/1 x8]}' % desc)
        vals, txt = sample_first(key, imgs, p, "flag", True, tries=2)
        if vals and all(isinstance(v, int) for v in vals):
            sel = [i for i, v in enumerate(vals) if (v == 1) == _wt]
            if len(sel) >= 2:
                return done(sel, "vote_flag=%s" % vals)
            score = [v if _wt else (1 - v) for v in vals]
            order = sorted(range(8), key=lambda i: (-score[i], i))
            return done(order, "vote_flag_approx=%s" % vals)
        return done(p_cells(txt), txt)

    if task in ("biggest_smallest", "biggest", "smallest"):
        p = base + ("Estimate each monster's overall BODY SIZE 0-100 (bigger number = larger body). "
                    'Reply ONLY JSON: {"size":[s0,s1,s2,s3,s4,s5,s6,s7]}')
        sz, txt = sample_first(key, imgs, p, "size", True, tries=2)
        if sz and all(isinstance(x, int) for x in sz):
            order = sorted(range(8), key=lambda i: sz[i])
            if task == "biggest":
                cells = order[-2:]
            elif task == "smallest":
                cells = order[:2]
            else:
                cells = [order[-1], order[0]]
            return done(cells, "vote_size=%s" % sz)
        return done(p_cells(txt), txt)

    p = base + ('Think cell by cell, use the reference. Then choose EXACTLY 2 cells. '
                'Reply ONLY final JSON: {"cells":[a,b]}')
    txt = call(key, imgs, p)
    r = done(p_cells(txt), txt)
    if r:
        return r
    p2 = base + 'Answer now with ONLY JSON {"cells":[a,b]}, two different numbers 0-7.'
    txt2 = call(key, imgs, p2, 400)
    return done(p_cells(txt2), txt2)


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
