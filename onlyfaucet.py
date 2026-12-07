#!/usr/bin/env python3
"""OnlyFaucet claimer — Seledroid HANYA buat mint cf_clearance, sisa HTTP + trixvler /solve-puzzle.

Alur:
  1. Seledroid -> buka onlyfaucet, tunggu cf_clearance (cookie + UA).
  2. requests session pakai cookie itu -> GET /faucet/currency/sol.
  3. Deteksi challenge: puzzle visual (monster lying) / IconCaptcha / Turnstile.
  4. Kalau puzzle visual -> kirim scene+ref ke trixvler /solve-puzzle, dapet koordinat.
  5. POST jawaban ke endpoint challenge (auto-detect dari HTML/JS).

Jalankan:
  python3 onlyfaucet.py            # input cookie -> pilih currency -> claim (loop)
  python3 onlyfaucet.py --probe    # cuma mint CF + dump struktur halaman
  python3 onlyfaucet.py --once     # satu percobaan lalu stop
  python3 onlyfaucet.py --login    # login manual via Seledroid
"""

import argparse
import base64
import json
import os
import re
import sys
import time

import requests
from curl_cffi import requests as cffi

HOST = "onlyfaucet.com"
BASE = "https://" + HOST
FAUCET_URL = BASE + "/faucet/currency/sol"
CFG_FILE = "config_ofa.json"
CURRENCIES = ["sol", "usdt", "usdc", "eth", "bnb", "pol", "trx", "ton", "ltc",
              "doge", "dash", "bch", "ada", "dgb", "xlm", "xmr", "xrp", "zec",
              "pepe", "trump", "fey"]


DEFAULT_UA = ("Mozilla/5.0 (Linux; Android 15; 23021RAA2Y Build/AQ3A.240829.003; wv) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/156.0.8078.47 "
              "Mobile Safari/537.36")


class PuzzleSkip(Exception):
    """Solver menandai scene ini low-confidence -> jangan submit (hindari penalty)."""


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_cfg():
    try:
        with open(CFG_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_cfg(cfg):
    try:
        with open(CFG_FILE, "w") as f:
            json.dump(cfg, f, indent=4)
    except Exception as e:
        log("save cfg gagal:", e)


def cf_blocked(text):
    low = (text or "").lower()
    title = (re.search(r"<title[^>]*>(.*?)</title>", text or "", re.I | re.S) or [None, ""])[1].lower()
    if "just a moment" in title or "attention required" in title:
        return True
    if "sorry, you have been blocked" in low:
        return True
    return False


# --- Seledroid: cf_clearance ONLY -------------------------------------------
def seledroid_cf(url):
    try:
        from seledroid import webdriver
    except ImportError:
        log("seledroid tidak terpasang")
        return {}, None
    log("Seledroid: buka halaman buat mint cf_clearance...")
    d = webdriver.Chrome(gui=True, pip_mode=True, accept_time_out=180, debug=True)
    try:
        d.get(url)
        cf = None
        for _ in range(20):
            try:
                cf = d.get_cookie("cf_clearance")
            except Exception:
                cf = None
            if cf:
                break
            time.sleep(2)
        ua = None
        try:
            ua = d.user_agent
        except Exception:
            pass
        if not ua:
            try:
                ua = d.execute_script("return navigator.userAgent;")
            except Exception:
                pass
        cf_cookies = {}
        try:
            for c in (d.get_cookies(url) or []):
                name = c.get("name")
                if name:
                    cf_cookies[name] = c.get("value") or ""
        except Exception:
            pass
        if cf and "cf_clearance" not in cf_cookies:
            if isinstance(cf, dict):
                cf = cf.get("value") or ""
            if isinstance(cf, str) and "=" in cf:
                cf = cf.split("=", 1)[1]
            if cf:
                cf_cookies["cf_clearance"] = cf
        log(f"cf_clearance: {'OK' if cf_cookies.get('cf_clearance') else 'GAGAL'} "
            f"— semua cookie: {list(cf_cookies.keys())}")
        return cf_cookies, ua
    finally:
        try:
            d.close()
        except Exception:
            pass


def build_session(cfg):
    ua = cfg.get("user_agent") or DEFAULT_UA
    s = cffi.Session(impersonate="chrome")
    s.headers.update({
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })
    for k, v in (cfg.get("cookies") or {}).items():
        s.cookies.set(k, v, domain=HOST, path="/")
    return s


def fetch(s, url, referer=None):
    r = s.get(url, headers={"Referer": referer or (BASE + "/")}, timeout=30)
    return r


def login_http(cfg):
    """Login Onlyfaucet: POST /auth/login {wallet, csrf} — Turnstile sedang OFF."""
    email = (cfg.get("email") or "").strip()
    if not email:
        log("login: 'email' kosong di config_ofa.json")
        return False
    s = build_session(cfg)
    try:
        r = s.get(BASE + "/", timeout=30)
        csrf = (re.search(r'name="csrf_token_name" value="([^"]+)"', r.text) or [None, ""])[1]
        if not csrf:
            log("login: csrf_token_name nggak ketemu")
            return False
        r2 = s.post(BASE + "/auth/login",
                    data={"wallet": email, "csrf_token_name": csrf},
                    headers={"Referer": BASE + "/", "Origin": BASE},
                    timeout=30, allow_redirects=True)
        ok = "logout" in (r2.text or "").lower()
        log(f"login {email}: {'OK' if ok else 'GAGAL'}")
        if ok:
            cfg["cookies"] = {c.name: c.value for c in s.cookies.jar}
            save_cfg(cfg)
        return ok
    except Exception as e:
        log("login error:", str(e)[:120])
        return False


# --- puzzle visual (via trixvler /solve-puzzle) -----------------------------
def parse_indices(text):
    m = re.search(r"\{[^{}]*indices[^{}]*\}", text or "", re.I | re.S)
    if m:
        try:
            return [int(x) for x in re.findall(r"\d+", m.group(0).split("[", 1)[-1])]
        except Exception:
            pass
    nums = [int(x) for x in re.findall(r"\d+", text or "")]
    return nums[:2] if nums else []


def parse_coords(text):
    """Ambil koordinat 'x,y' dari jawaban vision. Bisa format JSON {"points":[[x,y],..]}
    atau plain 'x,y;x,y'."""
    pts = []
    m = re.search(r"\{[^{}]*\}", text or "", re.S)
    seg = m.group(0) if m else (text or "")
    for a, b in re.findall(r"(\d{1,3})\s*[,:]\s*(\d{1,3})", seg):
        x, y = int(a), int(b)
        if 0 <= x <= 450 and 0 <= y <= 280:
            pts.append((x, y))
    if not pts:
        for a, b in re.findall(r"(\d{1,3})\s*[,:]\s*(\d{1,3})", text or ""):
            x, y = int(a), int(b)
            if 0 <= x <= 450 and 0 <= y <= 280:
                pts.append((x, y))
    return pts


def dataurl_to_bytes(u):
    if "," in u:
        return base64.b64decode(u.split(",", 1)[1])
    return base64.b64decode(u)


def solve_scene(s, instruksi):
    """GET /faucet/captcha_image -> scene+ref+prompt -> trixvler -> koordinat tap."""
    r = s.get(BASE + "/faucet/captcha_image",
              params={"_t": str(int(time.time() * 1000))},
              headers={"Accept": "application/json",
                       "Referer": FAUCET_URL},
              timeout=30)
    log("captcha_image", r.status_code, "len", len(r.text))
    if r.status_code != 200:
        raise RuntimeError(f"captcha_image HTTP {r.status_code}: {r.text[:120]}")
    d = r.json()
    scene_b = dataurl_to_bytes(d["scene"])
    ref_b = dataurl_to_bytes(d["ref"])
    q = d.get("q") or []
    sub = d.get("s") or ""
    prompt_text = "".join(str(p[0]) for p in q if isinstance(p, list) and p)
    if not prompt_text.strip():
        prompt_text = ("Tap these 3 shapes in order. Same shapes, seen in 3D. "
                       "Colour doesn't count.")
    log("prompt:", repr(prompt_text), "sub:", repr(sub))
    stamp = ""
    with open("ofa_prompt.json", "w") as f:
        json.dump({"q": q, "s": sub, "prompt": prompt_text}, f, ensure_ascii=False)
    with open("ofa_scene.png", "wb") as f:
        f.write(scene_b)
    with open("ofa_ref.png", "wb") as f:
        f.write(ref_b)
    try:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        adir = os.path.join("ofa_attempts", stamp)
        os.makedirs(adir, exist_ok=True)
        with open(os.path.join(adir, "scene.png"), "wb") as f:
            f.write(scene_b)
        with open(os.path.join(adir, "ref.png"), "wb") as f:
            f.write(ref_b)
        with open(os.path.join(adir, "prompt.json"), "w") as f:
            json.dump({"q": q, "s": sub, "prompt": prompt_text,
                       "ts": stamp}, f, ensure_ascii=False)
    except Exception:
        pass

    # Named tunnel tetap; retry menutup celah singkat saat runner berganti.
    trix_url = os.environ.get("TRIXVLER_VISION",
                              "https://trixvler.rikuzetsi.my.id/solve-puzzle")
    trix_key = os.environ.get("TRIXVLER_KEY",
                              "3502bbbf000671868c29b491b6f7eaef77da32e91f3cb5ce")
    b1 = base64.b64encode(scene_b).decode()
    b2 = base64.b64encode(ref_b).decode()
    payload = {"image": b1, "ref": b2, "prompt": prompt_text + " " + sub}
    headers = {"Authorization": "Bearer " + trix_key,
               "User-Agent": DEFAULT_UA,
               "Accept": "application/json"}
    transient = {502, 503, 504, 520, 521, 522, 523, 524}
    rr = None
    for attempt in range(4):
        try:
            rr = requests.post(trix_url, json=payload, headers=headers, timeout=115)
        except requests.RequestException as e:
            if attempt == 3:
                raise RuntimeError(f"trixvler connection gagal: {e}") from e
            wait = 5 * (2 ** attempt)
            log(f"trixvler connection transient -> retry {attempt + 2}/4 dalam {wait}s")
            time.sleep(wait)
            continue
        if rr.status_code not in transient or attempt == 3:
            break
        wait = 5 * (2 ** attempt)
        log(f"trixvler HTTP {rr.status_code} transient -> retry {attempt + 2}/4 dalam {wait}s")
        time.sleep(wait)
    if not rr.ok:
        raise RuntimeError(f"trixvler vision {rr.status_code}: {rr.text[:200]}")
    j = rr.json()
    log("vision:", j)
    if j.get("submit") is False or j.get("gated"):
        raise PuzzleSkip(str(j.get("error") or j.get("reason") or "low-confidence")[:120])
    if not j.get("ok") or not j.get("answer"):
        raise RuntimeError("vision gagal: " + str(j)[:120])
    if str(j.get("answer", "")).count(";") < 2:
        raise RuntimeError("vision answer bukan 3 titik: " + str(j.get("answer"))[:80])
    try:
        if stamp:
            adir = os.path.join("ofa_attempts", stamp)
            with open(os.path.join(adir, "answer.json"), "w") as f:
                json.dump({"answer": j.get("answer"), "task": j.get("task"),
                           "method": j.get("method"), "points": j.get("points"),
                           "prompt": prompt_text, "sub": sub}, f, ensure_ascii=False)
    except Exception:
        pass
    return j.get("answer", ""), j.get("task", ""), j.get("method", "")


def probe_html(html):
    """Dump struktur buat reverse-engineer endpoint."""
    log("=== PROBE ===")
    log("title:", (re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S) or [None, "?"])[1].strip()[:120])
    for pat, label in [
        (r"<form[^>]*>", "forms"),
        (r"<img[^>]*>", "imgs"),
        (r"<canvas[^>]*>", "canvas"),
        (r"action\s*[:=]\s*['\"]([^'\"]+)", "actions"),
        (r"(/[a-zA-Z0-9_/-]*(?:captcha|verify|claim|challenge|faucet)[a-zA-Z0-9_/-]*)", "endpoints"),
    ]:
        found = re.findall(pat, html, re.I)
        log(f"{label} ({len(found)}):", found[:12])
    js = re.findall(r"<script[^>]*src=['\"]([^'\"]+)", html, re.I)
    log("scripts:", js[:15])
    with open("ofa_dump.html", "w") as f:
        f.write(html)
    log("HTML disimpan ke ofa_dump.html")



TRUSTED = ('biggest_smallest', 'biggest', 'smallest', 'lying')


def ensure_cf(cfg, args):
    if not args.no_cf and not (cfg.get("cookies") or {}).get("cf_clearance"):
        log("cf_clearance belum ada — mint via Seledroid...")
        cc, ua = seledroid_cf(FAUCET_URL)
        if cc:
            cf_only = {k: v for k, v in cc.items() if k.startswith("cf_") or k.startswith("__cf")}
            cfg.setdefault("cookies", {}).update(cf_only)
            if ua:
                cfg["user_agent"] = ua
            save_cfg(cfg)
            log("cf_clearance minted")
        else:
            log("WARNING: cf_clearance gagal mint, pakai cookie lama")
    return build_session(cfg)


_consec_fail = 0


def block_secs(html):
    """Return remaining unlock seconds if the page is the 'temporarily blocked' page,
    else None. OnlyFaucet blocks after repeated failed captchas."""
    h = html or ""
    low = h.lower()
    if "temporarily blocked" not in low and "multiple failed captcha" not in low:
        return None
    seg = h
    m = re.search(r'id="block-countdown"[^>]*>(.*?)</span>', h, re.I | re.S)
    if m:
        seg = m.group(1)
    mm = re.search(r"(\d+)\s*minute", seg, re.I)
    ss = re.search(r"(\d+)\s*second", seg, re.I)
    mins = int(mm.group(1)) if mm else 0
    secs = int(ss.group(1)) if ss else 0
    total = mins * 60 + secs
    return total if total > 0 else 300


def claim_attempt(cfg, args):
    global _consec_fail
    s = ensure_cf(cfg, args)
    r = fetch(s, FAUCET_URL)
    if cf_blocked(r.text) and not args.no_cf:
        log("CF challenge — re-mint cf_clearance...")
        cc, ua = seledroid_cf(FAUCET_URL)
        if cc:
            cf_only = {k: v for k, v in cc.items() if k.startswith("cf_") or k.startswith("__cf")}
            cfg.setdefault("cookies", {}).update(cf_only)
            if ua:
                cfg["user_agent"] = ua
            save_cfg(cfg)
            s = build_session(cfg)
            r = fetch(s, FAUCET_URL)
    log("GET", r.status_code, "len", len(r.text))
    if cf_blocked(r.text):
        log("MASIH kena Cloudflare challenge.")
        return
    if 'loginform' in r.text.lower() or '/auth/login' in r.text:
        log("Session LOGIN habis — auto login...")
        if login_http(cfg):
            s = build_session(cfg)
            r = fetch(s, FAUCET_URL)
        else:
            log("auto login gagal — isi 'email' di config_ofa.json atau jalankan --login")
            return
    if r.status_code != 200:
        log("status bukan 200:", r.status_code)
        return

    html = r.text
    bs = block_secs(html)
    if bs is not None:
        log(f"AKUN DIBLOK sementara (failed captcha) — unlock dlm {bs}s")
        return ('block', bs)
    form = re.search(r'<form[^>]*id="([^"]+)"[^>]*action="([^"]+)"', html)
    if not form:
        form = re.search(r'<form[^>]*action="([^"]+)"[^>]*id="([^"]+)"', html)
    if not form:
        log("Form claim nggak ketemu.")
        return
    fid, action = form.group(1), form.group(2)
    csrf = (re.search(r'name="csrf_token_name" value="([^"]+)"', html) or [None, ""])[1]
    claim = (re.search(r'name="claim_token" value="([^"]+)"', html) or [None, ""])[1]
    captcha_needed = bool(re.search(r'captchaNeeded\s*=\s*true', html))
    log(f"form={fid} csrf={csrf[:8]}.. claim={claim[:8]}.. captcha={captcha_needed}")

    def get_claims(h):
        for m in re.finditer(r'fstats-label">Faucet Claims</span>\s*<span class="fstats-value">(\d+)', h):
            return int(m.group(1))
        return None

    before = get_claims(html)

    def do_post(extra=None):
        data = {"csrf_token_name": csrf, "claim_token": claim}
        if extra:
            data.update(extra)
        return s.post(action, data=data, timeout=30,
                      headers={"Referer": FAUCET_URL, "Origin": BASE,
                               "X-Requested-With": "XMLHttpRequest"})

    if captcha_needed:
        try:
            answer, task, method = solve_scene(s, "")
        except PuzzleSkip as e:
            log(f"captcha low-confidence ({e}) -> skip tanpa submit")
            return 'skip'
        except Exception as e:
            if 'blocked' in str(e).lower():
                log("captcha_image BLOCKED (rate-limit) -> backoff")
                return 'blocked'
            log("Gagal solve puzzle:", str(e)[:160])
            return 'error'
        log(f"captcha_answer = {answer} (task={task}, method={method})")
        log(f"submit (task={task}, method={method})")
        rr = do_post({"captcha_answer": answer})
    else:
        rr = do_post()
    log(f"POST: {rr.status_code} len={len(rr.text)}")
    try:
        with open("ofa_post.html", "w") as f:
            f.write(rr.text)
        dirs = sorted([d for d in os.listdir("ofa_attempts")
                       if os.path.isdir(os.path.join("ofa_attempts", d))], reverse=True)
        if dirs:
            adir = os.path.join("ofa_attempts", dirs[0])
            with open(os.path.join(adir, "post.html"), "w") as f:
                f.write(rr.text)
    except Exception:
        pass

    time.sleep(1.5)
    after = None
    for _ in range(3):
        try:
            chk = s.get(FAUCET_URL, timeout=25)
            after = get_claims(chk.text)
        except Exception:
            after = None
        if after is not None:
            break
        time.sleep(2)
    body = rr.text or ""
    bs = block_secs(body)
    if bs is not None:
        log(f"AKUN DIBLOK sementara stlh submit — unlock dlm {bs}s")
        return ('block', bs)
    sent = bool(re.search(r'has been sent to your FaucetPay account', body, re.I))
    failed = bool(re.search(r'Verification failed', body, re.I))
    counted = bool(before is not None and after is not None and after > before)
    if sent or counted:
        ok = True
    else:
        ok = False
    if ok:
        _consec_fail = 0
    elif failed or before is not None:
        _consec_fail += 1
    log("HASIL:", f"claims {before}->{after}", f"consec_fail={_consec_fail}",
        "CLAIM OK (sent)" if ok else
        ("GAGAL (Verification failed)" if failed else "(gagal / belum pasti)"))
    try:
        dirs = sorted([d for d in os.listdir("ofa_attempts")
                       if os.path.isdir(os.path.join("ofa_attempts", d))], reverse=True)
        if dirs:
            with open(os.path.join("ofa_attempts", dirs[0], "result.json"), "w") as f:
                json.dump({"before": before, "after": after, "ok": ok,
                           "answer": answer if captcha_needed else None,
                           "task": task if captcha_needed else None}, f)
    except Exception:
        pass
    return 'ok' if ok else 'fail'


def choose_currency(cfg):
    default = (cfg.get("currency") or "sol").lower()
    log("=== PILIH COIN/CURRENCY ===")
    log("Tersedia: " + ", ".join(CURRENCIES))
    try:
        raw = input(f">>> Currency [Enter={default}]: ").strip().lower()
    except EOFError:
        raw = ""
    cur = raw or default
    if cur not in CURRENCIES:
        log(f"'{cur}' nggak ada di daftar -> pakai {default}")
        cur = default
    return cur


def main():
    global FAUCET_URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-cf", action="store_true", help="skip mint CF, pakai cookie dari cfg")
    ap.add_argument("--login", action="store_true",
                    help="buka faucet di Seledroid, lu login manual, lalu simpan semua cookie")
    ap.add_argument("--input", action="store_true",
                    help="prompt input cookie + UA langsung dari terminal")
    ap.add_argument("--pick", action="store_true",
                    help="prompt pilih currency (default pakai config)")
    ap.add_argument("--loop", action="store_true", help="(default sudah loop; flag ini diabaikan)")
    ap.add_argument("--delay", type=int, default=15, help="jeda antar claim (detik, default 15)")
    ap.add_argument("--skip-delay", type=int, default=8, help="jeda sebelum refresh saat task di-skip (default 8)")
    ap.add_argument("--block-delay", type=int, default=300, help="jeda saat captcha_image diblok/rate-limit (default 300)")
    ap.add_argument("--safe", action="store_true", default=True,
                    help="(default ON) skip submit kalau task belum trusted")
    ap.add_argument("--force", action="store_true",
                    help="submit semua task walau belum trusted (risiko penalty/ban)")
    args = ap.parse_args()

    cfg = load_cfg()
    FAUCET_URL = BASE + "/faucet/currency/" + (cfg.get("currency") or "sol")

    if not args.login and not args.probe:
        saved = cfg.get("cookies") or {}
        email = (cfg.get("email") or "").strip()
        if args.input or (not saved and not email):
            log("=== COOKIE ===")
            if saved:
                log(f"Cookie tersimpan: {list(saved.keys())}")
                log("Paste cookie baru, atau tekan Enter buat pakai yang tersimpan.")
            else:
                log("Paste cookie string (name=value; name2=value2; ...), Enter 2x kalau selesai.")
            lines = []
            while True:
                try:
                    line = input()
                except EOFError:
                    break
                if line.strip() == "":
                    if lines or saved:
                        break
                    continue
                lines.append(line.strip())
            raw = "; ".join(lines).strip()
            if raw:
                cookies = {}
                for part in raw.split(";"):
                    part = part.strip()
                    if "=" in part:
                        k, v = part.split("=", 1)
                        cookies[k.strip()] = v.strip()
                log(f"Ketemu {len(cookies)} cookie: {list(cookies.keys())}")
                if cookies:
                    cfg["cookies"] = cookies
                    try:
                        ua = input(">>> User-Agent (Enter = pakai default): ").strip()
                    except EOFError:
                        ua = ""
                    if ua:
                        cfg["user_agent"] = ua
                    save_cfg(cfg)
                    log("Cookie disimpan.")
            elif not saved:
                log("Gak ada cookie, batal.")
                return

        if not (cfg.get("cookies") or {}).get("ci_session") and email:
            log("session belum ada — auto login:", email)
            login_http(cfg)

        if args.pick:
            cur = choose_currency(cfg)
        else:
            cur = (cfg.get("currency") or "sol").lower()
            if cur not in CURRENCIES:
                cur = "sol"
        cfg["currency"] = cur
        save_cfg(cfg)
        FAUCET_URL = BASE + "/faucet/currency/" + cur
        log("Currency:", cur, "->", FAUCET_URL)

    if args.login:
        try:
            from seledroid import webdriver
        except ImportError:
            log("seledroid tidak terpasang")
            return
        log("Buka faucet di Seledroid. SILAKAN LOGIN manual, lalu balik ke terminal & tekan Enter.")
        d = webdriver.Chrome(gui=True, pip_mode=True, accept_time_out=180, debug=True)
        try:
            d.get(FAUCET_URL)
            input(">>> Tekan Enter setelah login selesai...")
            allc = {}
            try:
                for c in (d.get_cookies(FAUCET_URL) or []):
                    name = c.get("name")
                    if name:
                        allc[name] = c.get("value") or ""
            except Exception as e:
                log("get_cookies err:", str(e)[:100])
            ua = None
            try:
                ua = d.execute_script("return navigator.userAgent;")
            except Exception:
                pass
            cfg["cookies"] = allc
            if ua:
                cfg["user_agent"] = ua
            save_cfg(cfg)
            log("Cookie tersimpan:", list(allc.keys()))
        finally:
            try:
                d.close()
            except Exception:
                pass
        return

    if args.probe:
        s = ensure_cf(cfg, args)
        r = fetch(s, FAUCET_URL)
        log("GET", r.status_code, "len", len(r.text), "final", r.url)
        probe_html(r.text)
        log("Mode probe selesai.")
        return

    while True:
        try:
            res = claim_attempt(cfg, args)
        except Exception as e:
            log("attempt error:", str(e)[:200]); res = 'error'
        if args.once:
            break
        if isinstance(res, tuple) and res and res[0] == 'block':
            wait = int(res[1]) + 15
        elif res == 'blocked':
            wait = args.block_delay
        elif res == 'skip':
            wait = args.skip_delay
        elif res == 'fail':
            wait = args.delay + min(150, 25 * max(1, _consec_fail))
        else:
            wait = args.delay
        nxt = time.strftime('%H:%M:%S', time.localtime(time.time() + wait))
        log(f"delay {wait}s -> berikutnya ~{nxt}")
        time.sleep(wait)


if __name__ == "__main__":
    main()
