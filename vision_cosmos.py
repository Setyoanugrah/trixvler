#!/usr/bin/env python3
"""SF Cosmos solver untuk trixvler — endpoint /solve-cosmos."""
import json, os, re, subprocess, sys, tempfile

URL = "https://crowllm.com/v1/chat/completions"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
KEY = ""
MODEL = "nemotron-3.5-super-vl-120b-a12b:free"
for pf in ("/tmp/mc/crowllm.env", "/home/runner/crowllm.env", os.path.expanduser("~/.crowllm.env")):
    try:
        for ln in open(pf):
            ln = ln.strip()
            if ln.startswith("CROWLLM_KEY="):
                KEY = ln.split("=", 1)[1].strip()
            if ln.startswith("CROWLLM_MODEL="):
                MODEL = ln.split("=", 1)[1].strip()
    except Exception:
        pass
KEY = KEY or os.environ.get("CROWLLM_KEY", "")
MODEL = os.environ.get("CROWLLM_MODEL") or MODEL

PROMPT = ("Output coordinates only. No thinking, no explanation.\n"
          "Image: 320x380. Top strip y<60 has 3 reference icons labeled 1,2,3 left to right.\n"
          "Below (y>=60) is a scene of scattered objects. For ref 1,2,3 in order, find the SAME object\n"
          "in the scene (same shape, color may differ) and give its CENTER pixel (x 0-319, y 60-379).\n"
          'STRICT: respond with ONLY: {"pts": [[x1,y1],[x2,y2],[x3,y3]]}')


def parse(txt):
    pts = None
    m = re.search(r'\{[^{}]*"pts"[^{}]*\}', txt or "", re.S)
    if m:
        try:
            pts = json.loads(m.group(0))["pts"]
        except Exception:
            pass
    if not pts:
        m = re.findall(r"\[\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*(?:,\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*){2}\]", txt or "", re.S)
        if m:
            try:
                pts = json.loads(m[-1])
            except Exception:
                pass
    if not pts:
        cand = []
        for a, b in re.findall(r"\[\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\]", txt or ""):
            x, y = int(a), int(b)
            if 0 <= x <= 319 and 60 <= y <= 379:
                cand.append([x, y])
        pts = cand[:3] if len(cand) >= 3 else None
    if not pts or len(pts) != 3:
        return None
    return [[max(0, min(319, int(round(p[0])))), max(60, min(379, int(round(p[1]))))] for p in pts]


def ask(img, model):
    body = {"model": model, "temperature": 0, "max_tokens": 1000,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}]}
    fd, pf = tempfile.mkstemp(suffix=".json", prefix="cos-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        out = subprocess.run(
            ["curl", "-s", "--max-time", "90", URL,
             "-H", "Authorization: Bearer " + KEY, "-H", "Content-Type: application/json",
             "-H", "User-Agent: " + UA, "-d", "@" + pf],
            capture_output=True, text=True).stdout
        return json.loads(out)["choices"][0]["message"]["content"] or ""
    finally:
        try:
            os.unlink(pf)
        except Exception:
            pass


def main():
    d = json.loads(sys.stdin.read())
    img = (d.get("image") or "").split(",", 1)[-1]
    if not img:
        print(json.dumps({"ok": False, "error": "missing-image", "pts": []}))
        return
    # nemotron VL dulu (sesuai permintaan), step-5 fallback. Maks 2 request.
    first = "nemotron-3.5-super-vl-120b-a12b:free"
    models = [first]
    for m in (MODEL, "step-5-preview:free"):
        if m and m not in models:
            models.append(m)
    for model in models:
        try:
            txt = ask(img, model)
            if "Rate limit" in txt:
                continue
            pts = parse(txt)
            if pts:
                print(json.dumps({"ok": True, "pts": pts, "method": "ai-crowllm", "model": model}))
                return
        except Exception:
            pass
    print(json.dumps({"ok": False, "error": "no-3-pts", "pts": []}))


if __name__ == "__main__":
    main()
