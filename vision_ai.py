import sys, json, base64, subprocess, tempfile, os, re, io, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = os.environ.get("BANSOS_URL", "https://bansos.gratis/v1/chat/completions")
EMP_URL = os.environ.get("EMP_URL", "https://api.empero.org/v1/chat/completions")
EMP_MODEL = os.environ.get("EMP_MODEL", "empero/otter-alpha")
EMP_KEYS = [k.strip() for k in ((os.environ.get("EMP_API_KEY") or os.environ.get("EMP_KEY") or "").split(",")) if k.strip()]
GROQ_URL = os.environ.get("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_KEYS = [k.strip() for k in (os.environ.get("GROQ_KEY") or "").split(",") if k.strip()]


LAST_PROVIDER = ["bansos"]


def _models_for_call():
    """Groq answers every call with the same model, so multi-model voting just burns quota."""
    return MODELS[:1] if GROQ_KEYS else MODELS


def _need_votes():
    return max(1, (len(_models_for_call()) + 1) // 2)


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
ENS_TMO = float(os.environ.get("BANSOS_ENSEMBLE_TIMEOUT", "15"))
ENS_BUDGET = float(os.environ.get("BANSOS_ENSEMBLE_BUDGET", "20"))
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"

W, H = 450, 280
CENTERS = [(int((c + 0.5) * W / 4), int((r + 0.5) * H / 2)) for r in range(2) for c in range(4)]


_ENV_FILES = ("/tmp/mc/bansos.env", "/home/runner/bansos.env", os.path.expanduser("~/.bansos.env"))


def _collect_keys(name):
    vals = []
    v = (os.environ.get(name) or "").strip()
    if v:
        vals.extend(x.strip() for x in v.split(",") if x.strip())
    for p in _ENV_FILES:
        try:
            for ln in open(p):
                ln = ln.strip()
                if ln.startswith(name + "="):
                    vals.extend(x.strip() for x in ln.split("=", 1)[1].split(",") if x.strip())
        except Exception:
            pass
    return vals


def load_keys():
    keys = []
    for src in ("BANSOS_KEY", "BANSOS_KEY_BACKUP", "BANSOS_KEYS"):
        for k in _collect_keys(src):
            if k and k not in keys:
                keys.append(k)
    return keys


def load_key():
    ks = load_keys()
    return ks[0] if ks else ""


_KEYS = None


def keys():
    global _KEYS
    if _KEYS is None:
        _KEYS = load_keys()
    return _KEYS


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
    elif re.search(r"\b(smallest|tiniest|small)\b", t):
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


def cv_cell_sizes(scene_b64):
    # biggest/smallest: the monster's drawn size ~= its saturated+outline pixel
    # area inside each 4x2 cell. Validated against a previously-correct answer.
    from PIL import Image, ImageChops
    raw = base64.b64decode(scene_b64)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    Wc, Hc = im.size
    cw, ch = Wc // 4, Hc // 2
    sizes = []
    for r in range(2):
        for c in range(4):
            cell = im.crop((c * cw, r * ch, (c + 1) * cw, (r + 1) * ch)).convert("HSV")
            S = cell.getchannel(1)
            V = cell.getchannel(2)
            col = ImageChops.multiply(S.point(lambda x: 255 if x > 90 else 0),
                                      V.point(lambda x: 255 if x > 90 else 0))
            dark = V.point(lambda x: 255 if x < 80 else 0)
            m = ImageChops.lighter(col, dark)
            sizes.append(m.histogram()[255])
    return sizes


def parse_count(prompt):
    """How many cells the task asks for: 1, 2, or None = all matching."""
    p = (prompt or "").lower()
    if re.search(r"\ball\b", p):
        return None
    m = re.search(r"tap (?:the|its) (\d+)\b", p)
    if m:
        return int(m.group(1))
    if "biggest" in p and "smallest" in p:
        return 2
    if "smallest one" in p or "biggest one" in p:
        return 1
    if re.search(r"\bone\b", p):
        return 1
    return 2


EXPECT_COUNT = [2]


def task_hint(task, prompt):
    t = (prompt or "").lower()
    if task == "parts":
        what = " and ".join([w for w in ("arms", "legs", "wings") if w in t]) or "parts"
        return ("ARMS = limbs sticking out sideways from the body; LEGS = the limbs at the "
                "bottom the monster stands on. Pick only the 2 monsters that have %s." % what)
    if task in ("lying", "upside"):
        return ("Judge the body orientation: lying = body horizontal / on its side; "
                "upside down = standing on its head.")
    if task == "stripes":
        return "Only the stripe PATTERN drawn on the body counts; ignore background stripes."
    if task == "no_wings":
        return "Pick the 2 monsters WITHOUT wings (all the others have wings)."
    if task == "no_legs":
        return "Pick the 2 monsters WITHOUT legs."
    if task == "no_arms":
        return "Pick the 2 monsters WITHOUT arms."
    if task == "same_wings":
        return "Image 2 is the reference; pick the 2 monsters whose wings match the reference."
    if task == "twins":
        return "Pick the 2 identical monsters (same parts)."
    if task == "missing":
        return "Pick the 2 monsters missing a part the others have."
    if task == "extra":
        return "Pick the 2 monsters that have an extra part."
    return ""


def ref_uri(ref_b64):
    if not ref_b64:
        return None
    raw = base64.b64decode(ref_b64[:64] + "=" * (-len(ref_b64[:64]) % 4))
    if raw.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    elif raw[:4] == b"RIFF":
        mime = "image/webp"
    elif raw.startswith(b"GIF8"):
        mime = "image/gif"
    else:
        mime = "image/png"
    return "data:%s;base64,%s" % (mime, ref_b64)


def _call_once(key, body, timeout, url=None):
    fd, tmp = tempfile.mkstemp(suffix=".json", prefix="crow-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        out = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-X", "POST", url or URL,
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
    if isinstance(j, dict) and j.get("error"):
        raise RuntimeError("api-error: " + json.dumps(j["error"])[:160])
    c = j.get("choices", [{}])[0].get("message", {}).get("content", "")
    if isinstance(c, list):
        c = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
    c = str(c)
    if not c.strip():
        raise RuntimeError("empty")
    return c


def call(key, images_b64, prompt, max_tokens=1400, model=None, timeout=115):
    content = [{"type": "text", "text": prompt}]
    for b in images_b64:
        content.append({"type": "image_url", "image_url": {"url": b}})
    body = {"model": model or MODEL, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    errs = []
    last = ""
    t0 = time.time()

    # Groq first: best accuracy on the monster benchmark (95.8%).
    if GROQ_KEYS:
        gbody = dict(body)
        gbody["model"] = GROQ_MODEL
        if "max_tokens" in gbody:
            gbody["max_completion_tokens"] = gbody.pop("max_tokens")
        for k in GROQ_KEYS:
            left = timeout - (time.time() - t0)
            if left <= 2:
                break
            try:
                LAST_PROVIDER[0] = "groq"
                return _call_once(k, gbody, max(2.0, left), url=GROQ_URL)
            except Exception as e:
                errs.append("groq: " + str(e)[:100])
                try:
                    with open(os.path.expanduser("~/.monster_ai.err"), "a") as _ef:
                        _ef.write("%s groq key..%s %s\n" % (time.strftime("%H:%M:%S"), k[-6:], str(e)[:140]))
                except Exception:
                    pass
                msg = str(e).lower()
                if "rate limit" in msg or "429" in msg or "tokens" in msg:
                    continue
                break

    # Empero second: free, no strict quota.
    if EMP_KEYS:
        ebody = dict(body)
        ebody["model"] = EMP_MODEL
        for k in EMP_KEYS:
            left = timeout - (time.time() - t0)
            if left <= 2:
                break
            try:
                LAST_PROVIDER[0] = "empero"
                return _call_once(k, ebody, max(2.0, left), url=EMP_URL)
            except Exception as e:
                errs.append("empero: " + str(e)[:100])
                break

    # bansos last: frequently down.
    order = [key] + [k for k in keys() if k != key]
    for i, k in enumerate(order):
        left = timeout - (time.time() - t0)
        if i > 0 and left <= 2:
            break
        budget = max(2.0, left)
        try:
            txt = _call_once(k, body, budget)
        except Exception as e:
            errs.append(str(e)[:120])
            if i < len(order) - 1:
                time.sleep(0.3)
            continue
        low = txt.lower()
        if ("429" in low or "queue" in low or "rate limit" in low or
                "quota" in low or "insufficient" in low):
            last = txt
            errs.append("throttled")
            if i < len(order) - 1:
                time.sleep(0.4)
            continue
        LAST_PROVIDER[0] = "bansos"
        return txt
    if errs:
        raise RuntimeError("ai-failed: " + " | ".join(errs[-3:]))
    return last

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
    return out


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


OBJS = []


def cells_to_pts(cells):
    if OBJS and all(0 <= c < len(OBJS) for c in cells):
        return [[int(round(OBJS[c]["cx"])), int(round(OBJS[c]["cy"]))] for c in cells]
    return [list(CENTERS[c]) for c in cells]


def finish(cells, task):
    cells = sorted(set(cells))
    n = EXPECT_COUNT[0]
    if n is None:
        if not cells:
            return None
    else:
        if len(cells) < n:
            return None
        cells = cells[:n]
    pts = cells_to_pts(cells)
    return {"ok": True, "cells": cells, "points": pts,
            "answer": ";".join("%d,%d" % (x, y) for x, y in pts),
            "task": task, "method": "ai-" + LAST_PROVIDER[0], "raw": ""}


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


def _ask_models(imgs, prompt, key, mt=500, tries=2):
    # query every ensemble model in parallel, keep the distinct "cells" answers.
    raws = {}
    t0 = time.time()
    for i in range(tries):
        remaining = [m for m in _models_for_call() if m not in raws]
        if not remaining:
            break
        left = ENS_BUDGET - (time.time() - t0)
        if left <= 2:
            break
        tout = max(3.0, min(ENS_TMO, left))
        with ThreadPoolExecutor(max_workers=len(remaining)) as ex:
            futs = {ex.submit(call, key, imgs, prompt, mt, m, tout): m for m in remaining}
            for f in as_completed(futs):
                m = futs[f]
                try:
                    txt = f.result()
                except Exception:
                    continue
                cs = p_cells(txt)
                if cs and len(set(cs)) >= 2:
                    raws[m] = sorted(set(cs))[:4]
        if len(raws) >= _need_votes():
            break
        if i < tries - 1:
            time.sleep(0.4)
    return raws


def _ask_all_text(imgs, prompt, key, mt=500, tries=2):
    # ensemble query, return raw model->text for custom parsing.
    raws = {}
    t0 = time.time()
    for i in range(tries):
        remaining = [m for m in _models_for_call() if m not in raws]
        if not remaining:
            break
        left = ENS_BUDGET - (time.time() - t0)
        if left <= 2:
            break
        tout = max(3.0, min(ENS_TMO, left))
        with ThreadPoolExecutor(max_workers=len(remaining)) as ex:
            futs = {ex.submit(call, key, imgs, prompt, mt, m, tout): m for m in remaining}
            for f in as_completed(futs):
                m = futs[f]
                try:
                    txt = f.result()
                except Exception:
                    continue
                if (txt or "").strip():
                    raws[m] = txt
        if len(raws) >= _need_votes():
            break
        if i < tries - 1:
            time.sleep(0.4)
    return raws


def _parse_bigsmall(txt):
    b = re.search(r'"biggest"\s*:\s*(\d)', txt or "")
    s = re.search(r'"smallest"\s*:\s*(\d)', txt or "")
    if b and s:
        bi, si = int(b.group(1)), int(s.group(1))
        if 0 <= bi <= 7 and 0 <= si <= 7 and bi != si:
            return bi, si
    return None


def _combine_bigsmall(cv_big, cv_small, votes):
    # CV is the base; a clear vision majority (>=2 models) may correct a cell.
    if len(votes) < 2:
        return cv_big, cv_small

    def decide(cv, idx):
        c = Counter(v[idx] for v in votes)
        cell, n = c.most_common(1)[0]
        return cell if (n >= 2 and cell != cv) else cv

    big = decide(cv_big, 0)
    small = decide(cv_small, 1)
    if big == small:
        return cv_big, cv_small
    return big, small


def _q_vote(imgs, prompt, key, keyname, kind="int", mt=1400, tries=2):
    # per-cell vote across the ensemble: int -> median, str -> majority.
    raws = {}
    t0 = time.time()
    for i in range(tries):
        remaining = [m for m in _models_for_call() if m not in raws]
        if not remaining:
            break
        left = ENS_BUDGET - (time.time() - t0)
        if left <= 2:
            break
        tout = max(3.0, min(ENS_TMO, left))
        with ThreadPoolExecutor(max_workers=len(remaining)) as ex:
            futs = {ex.submit(call, key, imgs, prompt, mt, m, tout): m for m in remaining}
            for f in as_completed(futs):
                m = futs[f]
                try:
                    txt = f.result()
                except Exception:
                    continue
                val = p_list8(txt, keyname)
                if val is not None:
                    raws[m] = val
        if len(raws) >= _need_votes():
            break
        if i < tries - 1:
            time.sleep(0.4)
    if not raws:
        return None, {}
    cols = list(raws.values())
    out = []
    for i in range(8):
        vals = [c[i] for c in cols if i < len(c)]
        if kind == "int" and vals and all(isinstance(x, int) for x in vals):
            vs = sorted(vals)
            out.append(vs[len(vs) // 2])
        elif kind == "str" and vals and all(isinstance(x, str) for x in vals):
            out.append(Counter(x.lower() for x in vals).most_common(1)[0][0])
        else:
            out.append(vals[0] if vals else None)
    return out, raws


def _direct(imgs, base, prompt, key, hint="", tries=2):
    p = base + (hint + " " if hint else "") + (
        'Choose the cell numbers the task asks for (1, 2 or more depending on the task). '
        'No explanation. Reply ONLY: {"cells":[a,b,...]}')
    raws = _ask_models(imgs, p, key, 500, tries)
    if not raws:
        return [], ""
    votes = Counter()
    for cs in raws.values():
        for c in cs:
            votes[c] += 1
    need = 2 if len(raws) >= 2 else 1
    cells = sorted(c for c, v in votes.items() if v >= need)
    if len(cells) < 2:
        cells = [c for c, _ in votes.most_common(2)]
    return sorted(cells), json.dumps(raws)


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
    "Image 1 is the SCENE (450x280 px). Image 2 shows THREE reference objects numbered "
    "1, 2, 3 from left to right. This is a 3D-STRUCTURE matching task, NOT a flat 2D "
    "outline/silhouette match. Each reference and each scene object is the same kind of "
    "solid 3D body seen from a different angle and colour. For each reference, first "
    "identify its 3D solid: number of faces, flat faces vs beveled/chamfered faces, any "
    "convex tab/protrusion or concave notch, and its symmetry. Then in Image 1 find the "
    "object that is the IDENTICAL 3D solid (same faces, bevels, tab/notch), even though it "
    "is rotated and coloured differently. Do not match the 2D projected outline. Look-alikes "
    "differ only by a small bevel, an extra facet, or a notch-vs-tab, so inspect the solid "
    "structure carefully. Return the CENTER pixel of the matching object for reference 1, "
    "then 2, then 3, in that order, each on a distinct object. Reply ONLY JSON: "
    "{\"pts\":[[x1,y1],[x2,y2],[x3,y3]]}"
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


def _cv_decode(b64):
    import numpy as np
    import cv2
    s = b64 or ""
    if s.strip().lower().startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    raw = base64.b64decode(s)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def _cv_scene_objs(sc):
    import numpy as np
    import cv2
    hsv = cv2.cvtColor(sc, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    m = (((hsv[:, :, 1] > 70) & (v > 45))).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objs = []
    for c in cs:
        a = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if a < 450 or w < 22 or h < 22 or w > 230 or h > 190:
            continue
        mm = np.zeros(m.shape, np.uint8)
        cv2.drawContours(mm, [c], -1, 255, -1)
        darkfrac = float(cv2.countNonZero((v < 110) & (mm > 0))) / max(1, a)
        if darkfrac < 0.015:
            continue
        mo = cv2.moments(c)
        if mo["m00"] == 0:
            continue
        objs.append((c, int(mo["m10"] / mo["m00"]), int(mo["m01"] / mo["m00"]), a))
    return objs


def _cv_ref_conts(rf):
    import numpy as np
    import cv2
    h, w = rf.shape[:2]
    cw = w // 3
    out = []
    for i in range(3):
        cell = rf[:, i * cw:(i + 1) * cw]
        h2 = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
        m = (((h2[:, :, 2] > 120) & (h2[:, :, 1] < 110))).astype(np.uint8) * 255
        cc, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cc = [c for c in cc if cv2.contourArea(c) > 300]
        if not cc:
            out.append(None)
            continue
        cc.sort(key=cv2.contourArea, reverse=True)
        out.append(cc[0])
    return out


def _cv_norm(contour, N=128, R=52.0):
    import numpy as np
    import cv2
    import math
    p = contour.reshape(-1, 2).astype(np.float64)
    mo = cv2.moments(contour)
    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    p = p - [cx, cy]
    rms = math.sqrt(float(np.mean(np.sum(p * p, axis=1)))) or 1.0
    p = p * (R / rms) + N / 2.0
    img = np.zeros((N, N), np.uint8)
    cv2.fillPoly(img, [p.astype(np.int32)], 255)
    return img


def _cv_iou(rc, oc, N=128):
    import numpy as np
    import cv2
    a = _cv_norm(rc, N)
    b0 = _cv_norm(oc, N)
    best = 0.0
    for ang in range(0, 360, 5):
        Mx = cv2.getRotationMatrix2D((N / 2, N / 2), ang, 1.0)
        b = cv2.warpAffine(b0, Mx, (N, N), flags=cv2.INTER_NEAREST)
        inter = cv2.countNonZero(cv2.bitwise_and(a, b))
        uni = cv2.countNonZero(cv2.bitwise_or(a, b))
        if uni:
            val = inter / uni
            if val > best:
                best = val
    return best


def solve_order3_cv(scene_b64, ref_b64):
    try:
        import cv2  # noqa: F401
        import numpy as np  # noqa: F401
    except Exception:
        return None
    try:
        sc = _cv_decode(scene_b64)
        rf = _cv_decode(ref_b64)
        if sc is None or rf is None:
            return None
        objs = _cv_scene_objs(sc)
        refs = _cv_ref_conts(rf)
        if len(objs) < 3 or any(r is None for r in refs):
            return None
        picks = []
        details = []
        for rc in refs:
            scored = [(_cv_iou(rc, c), cx, cy) for c, cx, cy, a in objs]
            scored.sort(key=lambda t: t[0], reverse=True)
            chosen = None
            for s, cx, cy in scored:
                if all(abs(cx - px) + abs(cy - py) > 18 for px, py in picks):
                    chosen = (s, cx, cy)
                    break
            if chosen is None:
                return None
            second = 0.0
            for s, cx, cy in scored:
                if (cx, cy) != (chosen[1], chosen[2]):
                    second = s
                    break
            picks.append((chosen[1], chosen[2]))
            details.append({"iou": round(chosen[0], 3),
                            "margin": round(chosen[0] - second, 3),
                            "xy": [chosen[1], chosen[2]]})
        if len({tuple(p) for p in picks}) < 3 or min(d["iou"] for d in details) < 0.55:
            return None
        return {"ok": True, "points": [[int(x), int(y)] for x, y in picks],
                "answer": ";".join("%d,%d" % (x, y) for x, y in picks),
                "task": "order3", "method": "cv-rot", "cv": details}
    except Exception:
        return None


CLASSIFY_PROMPT = (
    "There are 3 rows. In EACH row the LEFT tile is the REFERENCE (labeled REF1/REF2/REF3), a flat "
    "2D outline. The tiles to its right are candidate 3D objects, numbered 1..{N} from left to right. "
    "Exactly ONE candidate in each row is the SAME 3D SOLID as that row's reference, shown rotated in "
    "3D and recoloured; the rest are DIFFERENT solids.\n"
    "CRITICAL: do NOT choose by 2D outline similarity. The wrong candidates are deliberately drawn to "
    "resemble the reference's outline, and the correct one may be rotated so heavily that its 2D "
    "outline looks LESS similar. Silhouette is a trap.\n"
    "Decide by 3D STRUCTURE that survives rotation: relative proportions of the flat face, the "
    "number/position of notches, tabs, chamfers and ridges, thickness/bevel arrangement, and symmetry "
    "of the solid. Match the reference's STRUCTURE to the candidate's STRUCTURE.\n"
    "Reply ONLY JSON: {\"r1\":<n>,\"r2\":<n>,\"r3\":<n>} where each value is the candidate number "
    "(1..{N}) whose solid is the same as that row's reference."
)


def _cv_pts_norm(c, R=50.0):
    import numpy as np
    import cv2
    import math
    p = c.reshape(-1, 2).astype(np.float64)
    mo = cv2.moments(c)
    p = p - [mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]
    rms = math.sqrt(float(np.mean(np.sum(p * p, axis=1)))) or 1.0
    return p * (R / rms)


def _cv_resample(p, n=80):
    import numpy as np
    q = p.copy()
    if np.allclose(q[0], q[-1]):
        q = q[:-1]
    seg = np.r_[q, q[:1]]
    d = np.sqrt(((seg[1:] - seg[:-1]) ** 2).sum(1))
    L = d.sum()
    if L <= 0:
        return p[:n]
    cum = np.r_[0, np.cumsum(d)]
    ts = np.linspace(0, L, n, endpoint=False)
    idx = np.clip(np.searchsorted(cum, ts) - 1, 0, len(d) - 1)
    f = (ts - cum[idx]) / np.maximum(d[idx], 1e-9)
    return seg[idx] + f[:, None] * (seg[idx + 1] - seg[idx])


def _cv_chamfer(ra, oc):
    import numpy as np
    import math
    ob = _cv_resample(_cv_pts_norm(oc), 80)
    best = 9.0
    for ang in range(0, 360, 5):
        a = math.radians(ang)
        cs, sn = math.cos(a), math.sin(a)
        r = ob @ np.array([[cs, sn], [-sn, cs]])
        for s in (0.9, 0.95, 1.0, 1.05, 1.1):
            b = r * s
            D = np.sqrt(((ra[:, None, :] - b[None, :, :]) ** 2).sum(2))
            E = np.sqrt(((b[:, None, :] - ra[None, :, :]) ** 2).sum(2))
            ch = (D.min(1).mean() + E.min(1).mean()) / 100.0
            if ch < best:
                best = ch
    return best


def _cv_sheet(sc, rf, short):
    import numpy as np
    import cv2
    T, TI = 250, 216
    cw = rf.shape[1] // 3
    maxc = max(len(s) for s in short) if short else 3
    sheet = np.full((T * 3 + 8, T * (maxc + 1), 3), 255, np.uint8)
    for i, scored in enumerate(short):
        rimg = cv2.resize(rf[:, i * cw:(i + 1) * cw], (TI, TI), interpolation=cv2.INTER_LANCZOS4)
        y = i * T + 28
        sheet[y:y + TI, 5:5 + TI] = rimg
        cv2.putText(sheet, "REF%d" % (i + 1), (6, i * T + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
        for j, (_, cx, cy) in enumerate(scored):
            r = 60
            b = (max(0, cx - r), max(0, cy - r), min(sc.shape[1], cx + r), min(sc.shape[0], cy + r))
            im = sc[b[1]:b[3], b[0]:b[2]]
            s = max(im.shape[0], im.shape[1])
            sq = np.full((s, s, 3), 245, np.uint8)
            oy = (s - im.shape[0]) // 2
            ox = (s - im.shape[1]) // 2
            sq[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
            tile = cv2.resize(sq, (TI, TI), interpolation=cv2.INTER_LANCZOS4)
            x = (j + 1) * T + 5
            sheet[y:y + TI, x:x + TI] = tile
            cv2.putText(sheet, str(j + 1), (x + 4, i * T + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
    ok, buf = cv2.imencode(".png", sheet)
    return base64.b64encode(buf.tobytes()).decode() if ok else None


def _parse_rows(txt):
    out = {}
    for k in ("r1", "r2", "r3"):
        m = re.search(r'"%s"\s*:\s*([1-9])' % k, txt or "")
        if m:
            out[k] = int(m.group(1))
    return out


def solve_order3_vlm(scene_b64, ref_b64, key):
    """Sheet of per-reference chamfer candidates -> ask qwen ONLY -> submit qwen's pick.
    Chamfer pre-filtering removes look-alike distractors, which is what keeps qwen
    accurate here (the global numbered scene made it drift to wrong objects)."""
    try:
        import cv2  # noqa: F401
        import numpy as np  # noqa: F401
    except Exception:
        return None
    try:
        sc = _cv_decode(scene_b64)
        rf = _cv_decode(ref_b64)
        if sc is None or rf is None:
            return None
        objs = _cv_scene_objs(sc)
        refs = _cv_ref_conts(rf)
        if len(objs) < 3 or any(r is None for r in refs):
            return None
        short = []
        for rc in refs:
            ra = _cv_resample(_cv_pts_norm(rc), 80)
            scored = sorted([(_cv_chamfer(ra, c), cx, cy) for c, cx, cy, a in objs])[:8]
            if not scored:
                return None
            short.append(scored)
        n_cand = max(len(s) for s in short)
        prompt = CLASSIFY_PROMPT.replace("{N}", str(n_cand))
        png = _cv_sheet(sc, rf, short)
        if not png:
            return None
        uri = "data:image/png;base64," + png
        txt = _ask_qwen([uri], prompt, key, mt=200)
        rows = _parse_rows(txt)
        raw = (txt or "")[-90:]
        picks = []
        gate = []
        for ri in range(3):
            idx = rows.get("r%d" % (ri + 1))
            if idx is None or idx < 1 or idx > len(short[ri]):
                return {"ok": True, "submit": False,
                        "answered": 1 if (txt or "").strip() else 0,
                        "points": [], "answer": "", "task": "order3",
                        "method": "cv-qwen", "raws": {ORDER3_MODEL: raw}}
            gate.append({"ref": ri + 1, "chosen": idx, "cands": len(short[ri])})
            _, cx, cy = short[ri][idx - 1]
            picks.append((cx, cy))
        if len({tuple(p) for p in picks}) < 3:
            return {"ok": True, "submit": False, "answered": 1,
                    "points": [], "answer": "", "task": "order3",
                    "method": "cv-qwen", "raws": {ORDER3_MODEL: raw}}
        return {"ok": True, "submit": True, "answered": 1,
                "points": [[int(x), int(y)] for x, y in picks],
                "answer": ";".join("%d,%d" % (x, y) for x, y in picks),
                "task": "order3", "method": "cv-qwen",
                "gate": gate, "raws": {ORDER3_MODEL: raw}}
    except Exception:
        return None


GLOBAL_ORDER3_PROMPT = (
    "Image 1: a scene of 3D objects, each with a yellow number 1..{N} at its centre. "
    "Image 2: three reference objects in cells 1,2,3 (left to right).\n"
    "Match each reference to the scene object that is the SAME 3D SOLID (faces, "
    "bevels/chamfers, tabs/notches, symmetry) even if rotated and recoloured. Do NOT "
    "match colour or 2D outline; look-alikes are drawn to fool the outline.\n"
    "Reply ONLY JSON: {\"r1\":<scene#>,\"r2\":<scene#>,\"r3\":<scene#>}, all different."
)


def _tap_point(sc, contour):
    """Interior tap: centroid if it lies inside the solid, else pole of inaccessibility
    (distance-transform max). Avoids tapping the concave notch / outside an L or arrow."""
    import numpy as np
    import cv2
    x, y, w, h = cv2.boundingRect(contour)
    x0, y0 = max(0, x - 1), max(0, y - 1)
    x1, y1 = min(sc.shape[1], x + w + 1), min(sc.shape[0], y + h + 1)
    roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(roi, [contour - np.array([[x0, y0]])], -1, 255, -1)
    mo = cv2.moments(contour)
    if mo["m00"]:
        cx = int(round(mo["m10"] / mo["m00"]))
        cy = int(round(mo["m01"] / mo["m00"]))
        ix, iy = cx - x0, cy - y0
        if 0 <= ix < roi.shape[1] and 0 <= iy < roi.shape[0] and roi[iy, ix] > 0:
            return cx, cy
    dt = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
    _, _, _, ml = cv2.minMaxLoc(dt)
    return int(ml[0] + x0), int(ml[1] + y0)


def _scene_numbered(sc, objs, scale=2):
    import numpy as np  # noqa: F401
    import cv2
    out = cv2.resize(sc, (sc.shape[1] * scale, sc.shape[0] * scale),
                     interpolation=cv2.INTER_CUBIC)
    fs = 1.05 * scale
    th = max(2, int(round(1.1 * scale)))
    pads = int(round(4 * scale))
    for i, (_, cx, cy, _a) in enumerate(objs):
        txt = str(i + 1)
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        x = int(cx * scale - tw / 2)
        y = int(cy * scale + tht / 2)
        cv2.rectangle(out, (x - pads, y - tht - pads), (x + tw + pads, y + pads),
                      (0, 0, 0), -1)
        cv2.putText(out, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (0, 235, 255), th, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _png_uri(img):
    import cv2
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _parse_global(txt, n):
    out = {}
    for k in ("r1", "r2", "r3"):
        m = re.search(r'"%s"\s*:\s*(\d+)' % k, txt or "")
        if m:
            v = int(m.group(1))
            if 1 <= v <= n:
                out[k] = v
    return out


ORDER3_MODEL = os.environ.get("ORDER3_MODEL", "qwen4-max")


def _ask_qwen(imgs, prompt, key, mt=80):
    """Single reliable model for 3D-structure matching. claude/kimi agreed on WRONG
    answers during testing, so they are not trusted for order3."""
    try:
        return call(key, imgs, prompt, mt, ORDER3_MODEL, 95.0) or ""
    except Exception:
        return ""


def solve_order3_global(scene_b64, ref_b64, key):
    """Number every detected scene object, ask qwen which scene number matches each
    reference, then submit qwen's pick (3 distinct valid numbers). No chamfer pre-filter
    (so the right object can never be excluded); tap = interior point."""
    try:
        import cv2  # noqa: F401
        import numpy as np  # noqa: F401
    except Exception:
        return None
    try:
        sc = _cv_decode(scene_b64)
        rf = _cv_decode(ref_b64)
        if sc is None or rf is None:
            return None
        objs = _cv_scene_objs(sc)
        if len(objs) < 3 or len(objs) > 14:
            return None
        objs = sorted(objs, key=lambda o: (o[2] // 46, o[1]))
        n = len(objs)
        scene_uri = _scene_numbered(sc, objs)
        ref_uri2 = _png_uri(rf)
        if not scene_uri or not ref_uri2:
            return None
        prompt = GLOBAL_ORDER3_PROMPT.replace("{N}", str(n))
        txt = _ask_qwen([scene_uri, ref_uri2], prompt, key)
        got = _parse_global(txt, n)
        raw = (txt or "")[-90:]
        if len(got) != 3 or len(set(got.values())) < 3:
            return {"ok": True, "submit": False,
                    "answered": 1 if (txt or "").strip() else 0,
                    "points": [], "answer": "", "task": "order3",
                    "method": "global-qwen", "raws": {ORDER3_MODEL: raw}}
        picks = [got["r1"], got["r2"], got["r3"]]
        taps = [_tap_point(sc, objs[p - 1][0]) for p in picks]
        if len({tuple(t) for t in taps}) < 3:
            taps = [(objs[p - 1][1], objs[p - 1][2]) for p in picks]
        return {"ok": True, "submit": True, "answered": 1,
                "points": [[int(x), int(y)] for x, y in taps],
                "answer": ";".join("%d,%d" % (x, y) for x, y in taps),
                "task": "order3", "method": "global-qwen", "picks": picks,
                "raws": {ORDER3_MODEL: raw}}
    except Exception:
        return None


def solve_order3(scene_b64, ref_b64, key):
    # Chamfer-candidate sheet + qwen (submit qwen's pick). Chamfer pre-filter keeps the
    # right object in the shortlist and removes look-alikes, which is what made qwen
    # accurate on the known-success samples.
    r = solve_order3_vlm(scene_b64, ref_b64, key)
    if r:
        return r
    return {"ok": True, "submit": False, "points": [], "answer": "",
            "task": "order3", "method": "cv-qwen", "reason": "no-detection"}


def _grid_numbered_uri(img_b64, rows, cols):
    import numpy as np
    import cv2
    if img_b64.startswith("data:"):
        img_b64 = img_b64.split(",", 1)[1]
    raw = base64.b64decode(img_b64)
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError("bad-image")
    H0, W0 = im.shape[:2]
    scale = max(2, int(round(660.0 / max(1, W0))))
    im = cv2.resize(im, (W0 * scale, H0 * scale), interpolation=cv2.INTER_CUBIC)
    H, W = im.shape[:2]
    cw, ch = W / cols, H / rows
    fs = max(0.5, min(cw, ch) / 125.0)
    thick = max(1, int(round(scale * 0.9)))
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        x = int(c * cw + 3)
        y = int(r * ch + fs * 30 + 3)
        txt = str(i + 1)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        cv2.rectangle(im, (x - 2, y - th - 5), (x + tw + 6, y + 5), (0, 0, 0), -1)
        cv2.putText(im, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 235, 255), thick, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", im)
    uri = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
    return uri, (W0, H0)


def _parse_cellsN(text, n):
    text = text or ""
    ms = re.findall(r'"cells"\s*:\s*\[([^\]]*)\]', text)
    if ms:
        raw = re.findall(r"\d+", ms[-1])
    else:
        raw = re.findall(r"\b([1-9])\b", text)
    out = []
    for x in raw:
        v = int(x)
        if 1 <= v <= n and v not in out:
            out.append(v)
    return out


def solve_grid(img_b64, label, rows, cols, key):
    rows = int(rows or 3)
    cols = int(cols or 3)
    n = rows * cols
    try:
        uri, (W0, H0) = _grid_numbered_uri(img_b64, rows, cols)
    except Exception as e:
        return {"ok": False, "task": "grid", "error": "grid-image: " + str(e)[:120],
                "points": [], "cells": []}
    prompt = ("This image is a %dx%d grid. Cells are numbered 1..%d row-major "
              "(numbers drawn in yellow). TASK: %s. Check EVERY cell and decide if it "
              'matches the task. Reply ONLY compact JSON {"cells":[matching cell numbers]}.'
              % (rows, cols, n, label or "tap the matching ones"))
    votes = {}
    raws = {}
    answered = 0
    for m in _models_for_call():
        try:
            txt = call(key, [uri], prompt, 120, model=m)
        except Exception:
            continue
        cs = _parse_cellsN(txt, n)
        answered += 1
        raws[m] = cs
        for c in cs:
            votes[c] = votes.get(c, 0) + 1
    if answered == 0:
        return {"ok": False, "task": "grid", "error": "no-model-response",
                "points": [], "cells": [], "votes": raws}
    need = 2 if answered >= 2 else 1
    cells = sorted(c for c, v in votes.items() if v >= need)
    if not cells:
        return {"ok": False, "task": "grid", "error": "no-consensus",
                "points": [], "cells": [], "votes": raws}
    cw, ch = W0 / cols, H0 / rows
    pts = []
    for c in cells:
        r, cc = divmod(c - 1, cols)
        pts.append([int((cc + 0.5) * cw), int((r + 0.5) * ch)])
    while len(pts) < 2:
        pts.append(list(pts[0]))
    return {"ok": True, "task": "grid", "cells": cells, "points": pts,
            "answer": ";".join("%d,%d" % (x, y) for x, y in pts),
            "rows": rows, "cols": cols, "votes": raws, "method": "ai-" + LAST_PROVIDER[0]}


def solve(scene_b64, ref_b64, prompt, key):
    if (prompt or "").lstrip().upper().startswith("GRIDCAP"):
        m = re.search(r"rows\s*=\s*(\d+)", prompt, re.I)
        rows = int(m.group(1)) if m else 3
        m = re.search(r"cols\s*=\s*(\d+)", prompt, re.I)
        cols = int(m.group(1)) if m else 3
        label = prompt.split("::", 1)[1].strip() if "::" in prompt else prompt
        return solve_grid(scene_b64, label, rows, cols, key)
    if _is_order3(prompt, ref_b64):
        r = solve_order3(scene_b64, ref_b64, key)
        return r
    global OBJS
    task, eye_n = parse_task(prompt)
    EXPECT_COUNT[0] = parse_count(prompt)
    OBJS = []
    mont = None
    try:
        import monster_detect as md
        OBJS = md.detect(scene_b64)
        if len(OBJS) >= 3:
            mont = md.montage_b64(OBJS)
        else:
            OBJS = []
    except Exception:
        OBJS = []
    if not mont:
        mont = montage_b64(scene_b64, scale=float(os.environ.get("MONT_SCALE", "2.6")))
    imgs = ["data:image/jpeg;base64," + mont]
    ru = ref_uri(ref_b64)
    if ru:
        imgs.append(ru)
    if OBJS:
        head = ("Image 1 shows the %d monsters numbered 0-%d in reading order "
                "(each tile has its yellow number at the top-left). "
                "Image 2 is the reference.\nTask: " % (len(OBJS), len(OBJS) - 1))
    else:
        head = ("Image 1 is a montage of 8 monster cells; each cell has a big yellow number 0-7 at its top-left "
                "(top row 0 1 2 3, bottom row 4 5 6 7). Image 2 is the reference.\nTask: ")
    base = (head + (prompt or "") +
            ("\nFind ALL matching cells (1 or more)." if EXPECT_COUNT[0] is None
             else "\nFind EXACTLY %d matching cell%s." % (EXPECT_COUNT[0], "" if EXPECT_COUNT[0] == 1 else "s")))

    if task in ("biggest_smallest", "biggest", "smallest"):
        try:
            sz = [o["area"] for o in OBJS] if OBJS else cv_cell_sizes(scene_b64)
        except Exception:
            sz = None
        n = len(sz) if sz else 0
        if sz and n >= 3 and max(sz) > 0:
            med = sorted(sz)[n // 2]
            if task == "biggest_smallest":
                big = max(range(n), key=lambda i: sz[i])
                small = min(range(n), key=lambda i: sz[i])
                votes = []
                try:
                    p = base + ('Find the cell with the BIGGEST monster and the cell with the '
                                'SMALLEST monster. Reply ONLY {"biggest":<cell>,"smallest":<cell>}.')
                    for txt in _ask_all_text(imgs, p, key, 300).values():
                        v = _parse_bigsmall(txt)
                        if v:
                            votes.append(v)
                except Exception:
                    pass
                if votes:
                    big, small = _combine_bigsmall(big, small, votes)
                if big != small:
                    r = finish([big, small], task)
                    if r:
                        r["raw"] = "cvsizes=%s vision=%s" % (sz, votes)
                        return r
            elif task == "biggest":
                order = sorted(range(n), key=lambda i: -sz[i])
                r = finish(order[:EXPECT_COUNT[0] or 2], task)
                if r:
                    r["raw"] = "cvsizes=%s" % sz
                    return r
            else:
                small = [i for i in range(n) if sz[i] < med * 0.65]
                if EXPECT_COUNT[0]:
                    small = sorted(range(n), key=lambda i: sz[i])[:EXPECT_COUNT[0]]
                elif not small:
                    small = [min(range(n), key=lambda i: sz[i])]
                r = finish(small, task)
                if r:
                    r["raw"] = "cvsizes=%s small=%s" % (sz, small)
                    return r

    if task == "eyes" and eye_n is not None:
        p = base + ('Count white eyeballs in each cell. Reply ONLY {"counts":[c0,c1,c2,c3,c4,c5,c6,c7]} (integers).')
        counts, raws = _q_vote(imgs, p, key, "counts", "int")
        if counts and all(isinstance(x, int) for x in counts):
            exact = [i for i, c in enumerate(counts) if c == eye_n]
            cells = exact if len(exact) >= 2 else sorted(range(8), key=lambda i: (abs(counts[i] - eye_n), i))
            r = finish(cells[:2], task)
            if r:
                r["raw"] = "counts=%s" % counts
                return r
        cells, txt = _direct(imgs, base, prompt, key, hint=task_hint(task, prompt))
        r = finish(cells, task)
        if r:
            r["raw"] = (txt or "")[-300:]
            return r

    if task == "different_body":
        p = base + ("Most monsters share ONE body shape; exactly 2 differ. For each cell write 'round' if the body "
                    "is roughly as wide as tall else 'oval'. Reply ONLY {\"shape\":[8 values]}.")
        shapes, raws = _q_vote(imgs, p, key, "shape", "str")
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
        cells, txt = _direct(imgs, base, prompt, key, hint=task_hint(task, prompt))
        r = finish(cells, task)
        if r:
            r["raw"] = (txt or "")[-300:]
            return r

    cells, txt = _direct(imgs, base, prompt, key, hint=task_hint(task, prompt))
    r = finish(cells, task)
    if r:
        r["raw"] = (txt or "")[-300:]
        return r

    if EXPECT_COUNT[0] is None:
        n = len(OBJS) if OBJS else 8
        p = base + ("For EACH numbered monster decide independently whether it matches the task. "
                    "Reply ONLY {\"flags\":[...]} with exactly %d values, each \"y\" or \"n\"." % n)
        raws = _ask_all_text(imgs, p, key, 400)
        flags = None
        for txt in raws.values():
            m = re.search(r'"flags"\s*:\s*\[([^\]]*)\]', txt or "")
            if not m:
                continue
            toks = re.findall(r'\b(y|n|yes|no|true|false)\b', m.group(1), re.I)
            if len(toks) == n:
                flags = [t.lower() in ("y", "yes", "true") for t in toks]
                break
        if flags:
            cells = [i for i, f in enumerate(flags) if f]
            r = finish(cells, task)
            if r:
                r["raw"] = "flags=" + "".join("y" if f else "n" for f in flags)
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
                          "task": task, "method": "ai-" + LAST_PROVIDER[0]}))
