import sys, json, base64, subprocess, tempfile, os, re, time

URL = os.environ.get("CROWLLM_URL", "https://crowllm.com/v1/chat/completions")
MODEL = os.environ.get("CROWLLM_MODEL", "hy4-flash:free")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"

W, H = 450, 280
CENTERS = [(int((c + 0.5) * W / 4), int((r + 0.5) * H / 2)) for r in range(2) for c in range(4)]

SYS = (
    "You solve a visual CAPTCHA. The SCENE is a 4-column x 2-row grid of 8 cartoon "
    "monster tiles. Cell numbering is row-major:\n"
    "  TOP row    ->  0  1  2  3\n"
    "  BOTTOM row ->  4  5  6  7\n"
    "If a second REFERENCE image is given, it shows the target monster type to match. "
    "Follow the Instruction and choose EXACTLY 2 cells. "
    'Answer with ONLY this JSON and nothing else: {"cells":[a,b]}'
)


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


def mime(b64):
    return "image/jpeg" if b64.startswith("/9j/") else "image/png"


def parse_task(prompt):
    t = re.sub(r"\s+", " ", (prompt or "").lower()).strip()
    parts = tuple(p for p in ("arms", "legs", "wings") if p in t)
    if "twin" in t or "identical" in t or "same parts" in t:
        return "twins"
    if "missing" in t:
        return "missing"
    if "extra part" in t or "part added" in t:
        return "extra"
    if "no wing" in t or "without wing" in t:
        return "no_wings"
    if "no leg" in t or "without leg" in t:
        return "no_legs"
    if "no arm" in t or "without arm" in t:
        return "no_arms"
    if "same wing" in t:
        return "same_wings"
    if len(parts) >= 1:
        return "parts"
    if "eye" in t:
        return "eyes"
    if "stripe" in t:
        return "stripes"
    if "upside" in t or "on their head" in t or "on its head" in t:
        return "upside"
    if "lying" in t or "on their side" in t or "on its side" in t:
        return "lying"
    if ("biggest" in t or "largest" in t) and ("smallest" in t or "tiniest" in t):
        return "biggest_smallest"
    if "biggest" in t or "largest" in t:
        return "biggest"
    if "smallest" in t or "tiniest" in t:
        return "smallest"
    if "different body" in t:
        return "different_body"
    return "unknown"


def call(image_b64, ref_b64, prompt, key):
    content = [{"type": "text", "text":
                SYS + "\n\nInstruction: " + (prompt or "Tap the 2 requested monsters")}]
    urls = []
    if image_b64:
        urls.append("data:%s;base64,%s" % (mime(image_b64), image_b64))
    if ref_b64:
        urls.append("data:%s;base64,%s" % (mime(ref_b64), ref_b64))
    for u in urls:
        content.append({"type": "image_url", "image_url": {"url": u}})

    body = {"model": MODEL, "temperature": 0, "max_tokens": 2000,
            "messages": [{"role": "user", "content": content}]}
    fd, tmp = tempfile.mkstemp(suffix=".json", prefix="crow-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        args = ["curl", "-sS", "--max-time", "115", "-X", "POST", URL,
                "-H", "Authorization: Bearer " + key,
                "-H", "Content-Type: application/json",
                "-H", "User-Agent: " + UA,
                "--data-binary", "@" + tmp]
        p = subprocess.run(args, capture_output=True, text=True)
        raw = p.stdout or ""
        if not raw.strip():
            raise RuntimeError("empty-response: " + (p.stderr or "")[:160])
        j = json.loads(raw)
    finally:
        try:
            os.unlink(tmp)
        except Exception:
            pass
    c = j.get("choices", [{}])[0].get("message", {}).get("content", "")
    if isinstance(c, list):
        c = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
    return str(c).strip()


def parse_cells(text, need=2):
    cells = []
    m = re.search(r'"cells"\s*:\s*\[([^\]]*)\]', text or "")
    if m:
        cells = [int(x) for x in re.findall(r"\d+", m.group(1)) if 0 <= int(x) <= 7]
    if len(set(cells)) < need:
        # fallback: last distinct digits 0-7
        digs = [int(x) for x in re.findall(r"\b([0-7])\b", text or "")]
        cells = digs
    out = []
    for c in cells:
        if c not in out:
            out.append(c)
    return out[:need]


def solve(image_b64, ref_b64, prompt, key):
    last = ""
    for attempt in range(2):
        txt = call(image_b64, ref_b64, prompt, key)
        last = txt
        cs = parse_cells(txt, 2)
        if len(cs) >= 2:
            pts = [list(CENTERS[c]) for c in cs]
            return {"ok": True, "cells": cs, "points": pts,
                    "answer": ";".join("%d,%d" % (x, y) for x, y in pts),
                    "task": parse_task(prompt), "method": "ai-crowllm",
                    "raw": txt[:300]}
        time.sleep(1)
    return {"ok": False, "task": parse_task(prompt), "method": "ai-crowllm",
            "points": [], "answer": "", "raw": last[:300]}


if __name__ == "__main__":
    d = json.loads(sys.stdin.read())
    try:
        key = load_key()
        if not key:
            raise RuntimeError("missing-crowllm-key")
        print(json.dumps(solve(d.get("image", ""), d.get("ref", ""), d.get("prompt", ""), key)))
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)[:200], "points": [], "answer": "",
                          "task": parse_task(d.get("prompt", "")), "method": "ai-crowllm"}))
