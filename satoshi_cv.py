#!/usr/bin/env python3
"""SatoshiFaucet 'Tap the objects in order' — hybrid solver.
CV (blob deteksi) -> koordinat presisi. AI (nemotron VL via crowllm) -> matching ikon referensi.
Input JSON stdin: {image: b64 (full screenshot/scena), refs: b64 [ikon 1..N], order: N (opsional)}
Output: {ok, answer:"x1,y1;...", indices, confidence, debug}
"""
import base64, json, os, re, sys, time
import cv2
import numpy as np
import requests

CROWLLM = os.environ.get('CROWLLM_URL', 'https://crowllm.com/v1/chat/completions')
CROWLLM_KEY = os.environ.get('CROWLLM_KEY', '')
VL_MODEL = os.environ.get('CROWLLM_MODEL', 'nemotron-3.5-super-vl-120b-a12b:free')


def b64img(b):
    b = re.sub(r'^data:image/\w+;base64,', '', b or '')
    if not b:
        return None
    return cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), cv2.IMREAD_COLOR)


def find_scene_objects(img):
    """Deteksi objek glowing di background gelap. Return list (cx, cy, w, h, crop)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    hue, val = hsv[:, :, 0], hsv[:, :, 2]
    # objek = terang; tambahan: sangat jenuh DAN cukup terang (neon)
    mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]
    neon = cv2.bitwise_and(cv2.threshold(sat, 200, 255, cv2.THRESH_BINARY)[1],
                           cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)[1])
    # objek merah/oranye gelap (komet, roket) yang lolos dari ambang kecerahan
    red = (((hue < 25) | (hue > 165)) & (sat > 140) & (val > 100)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(cv2.bitwise_or(mask, neon), red)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = img.shape[:2]
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if area < 900 or w < 18 or h < 18:
            continue
        if w > W * 0.5 or h > H * 0.5:  # noise band/glow besar
            continue
        fill = area / float(w * h)
        if fill < 0.08:
            continue
        cx, cy = x + w // 2, y + h // 2
        pad = 8
        crop = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        out.append({'x': cx, 'y': cy, 'w': w, 'h': h, 'area': int(area), 'crop': crop})
    out.sort(key=lambda o: -o['area'])
    # buang overlap (blob dalam blob)
    keep = []
    for o in out:
        if all(abs(o['x'] - k['x']) > (o['w'] + k['w']) / 2 or abs(o['y'] - k['y']) > (o['h'] + k['h']) / 2 for k in keep):
            keep.append(o)
    return keep[:10]


def sil_norm(mask, size=48):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = size / max(h, w)
    crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.uint8)
    oy, ox = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return canvas > 127


def ref_sil(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    th = cv2.threshold(g, 200, 255, cv2.THRESH_BINARY)[1]
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    m = np.zeros_like(th)
    cv2.drawContours(m, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return sil_norm(m)


def obj_sil(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    med = np.median(g[g < np.percentile(g, 60)])
    th = (g > max(110, med + 35)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 40:
        return None
    m = np.zeros_like(th)
    cv2.drawContours(m, [c.astype(np.int32)], -1, 255, -1)
    return sil_norm(m)


def iou(a, b):
    return float((a & b).sum()) / max(1, float((a | b).sum()))


def obj_sil_multi(crop):
    """Beberapa versi mask (ambang berbeda) — glow bikin batas objek kabur."""
    out = []
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for th in (150, 175, 200):
        m = (g > th).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 60:
            continue
        mm = np.zeros_like(m)
        cv2.drawContours(mm, [c.astype(np.int32)], -1, 255, -1)
        s = sil_norm(mm)
        if s is not None:
            out.append(s)
    return out


def match_by_shape(refs, objs):
    """Assignment global: cari kombinasi (unik) yang memaksimalkan total IoU."""
    import itertools
    obj_sils = [obj_sil_multi(o['crop']) for o in objs]
    ref_sils = [ref_sil(r) for r in refs]
    n = len([r for r in ref_sils if r is not None])
    if n == 0 or len(objs) < n:
        return [None] * len(ref_sils)
    # skor[i][j]
    score = []
    for rs in ref_sils:
        row = []
        for sils in obj_sils:
            if rs is None or not sils:
                row.append(0.0)
                continue
            best = 0.0
            for os_ in sils:
                for scale in (0.9, 1.0, 1.15):
                    h = min(48, int(48 * scale))
                    rs2 = cv2.resize(rs.astype(np.uint8) * 255, (h, h)) > 127
                    canvas = np.zeros((48, 48), bool)
                    oy = (48 - h) // 2
                    canvas[oy:oy + h, 0:h] = rs2
                    best = max(best, iou(canvas, os_))
            row.append(best)
        score.append(row)
    # brute force kombinasi unik (kolom) maksimum total
    best_total, best_combo = -1, None
    for combo in itertools.permutations(range(len(objs)), n):
        if len(set(combo)) < n:
            continue
        total = sum(score[i][combo[i]] for i in range(n))
        if total > best_total:
            best_total, best_combo = total, combo
    return list(best_combo)


def match_by_dino(refs, objs):
    """DINOv2 embedding similarity (butuh torch — ada di runner GH). Return (indices, confidence)."""
    try:
        from vision_cv import dino_similarity
    except Exception as e:
        raise ImportError(str(e))
    n = len([r for r in refs if r is not None])
    crops = [o['crop'] for o in objs]
    # matriks skor per ref
    score = []
    for r in refs:
        if r is None:
            score.append(None)
            continue
        s = dino_similarity(crops, r, size=224)
        score.append(np.asarray(s, dtype=float))
    import itertools
    best_total, best_combo = -1e9, None
    for combo in itertools.permutations(range(len(objs)), n):
        total = sum(score[i][combo[i]] for i in range(n))
        if total > best_total:
            best_total, best_combo = total, combo
    # confidence: jarak skor kombinasi terbaik vs kedua terbaik
    totals = sorted((sum(score[i][c[i]] for i in range(n))
                     for c in itertools.permutations(range(len(objs)), n)), reverse=True)
    conf = 0.0
    if len(totals) > 1:
        conf = min(1.0, max(0.0, (totals[0] - totals[1]) / (abs(totals[0]) + 1e-6)))
    return list(best_combo), conf


def labeled_sheet(objs, refs):
    """Compose 3 baris: 'REFS' + ikon R1..Rn, garis, 'OBJECTS' + objek A,B,C... (offset biar gak nyambung vertikal)"""
    cells = [r for r in refs if r is not None]
    n_ref = len(cells)
    allc = cells + [o['crop'] for o in objs]
    ch = 90
    resized = []
    for c in allc:
        h, w = c.shape[:2]
        s = min(ch / h, ch / w)
        resized.append(cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s)))))
    cw = ch + 26                      # lebar slot
    cols = max(len(resized), 1) + 1
    H = 3 * (ch + 26) + 20
    sheet = np.full((H, cols * cw + 20, 3), 25, np.uint8)
    # label baris
    cv2.putText(sheet, 'REFERENCE ICONS (R1 = first, R2 = second, R3 = third):',
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1)
    cv2.line(sheet, (8, ch + 34), (cols * cw + 8, ch + 34), (90, 90, 90), 2)
    cv2.putText(sheet, 'SCENE OBJECTS (choose matching letters):',
                (10, 2 * (ch + 26) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 120), 1)
    x = 14
    for i, c in enumerate(resized[:n_ref]):
        h, w = c.shape[:2]
        sheet[24:24 + h, x:x + w] = c
        cv2.putText(sheet, f'R{i + 1}', (x, ch + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 2)
        x += cw
    x = 14 + cw // 2                  # offset setengah slot: gak sejajar dgn refs
    letters = 'ABCDEFGHIJ'
    base = 2 * (ch + 26) + 22
    for i, c in enumerate(resized[n_ref:]):
        h, w = c.shape[:2]
        sheet[base:base + h, x:x + w] = c
        cv2.putText(sheet, letters[i], (x, base + h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        x += cw
    return sheet, letters[:len(objs)]


def ask_ai(sheet_b64, n_ref, letters):
    prompt = (
        "Captcha 'Tap the objects in order'. Image: top row = reference icons labeled R1..R"
        + str(n_ref) + " (yellow labels). Bottom row = scene objects labeled "
        + letters + " (green labels). For EACH reference Ri (in order 1.."
        + str(n_ref) + ") pick the scene object letter with the SAME shape/object type "
        "(ignore color differences and rotation; shape & identity matter). "
        "Final answer must be ONE line starting with 'MATCH:' followed by exactly "
        + str(n_ref) + " letters separated by commas, e.g. MATCH: A,C,B. "
        "Write that MATCH line FIRST, immediately, before any other text."
    )
    body = {
        'model': VL_MODEL,
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + sheet_b64}},
        ]}],
        'max_tokens': 1000,
        'temperature': 0,
    }
    content = None
    for attempt in range(4):
        try:
            r = requests.post(CROWLLM, json=body,
                              headers={'Authorization': 'Bearer ' + CROWLLM_KEY}, timeout=120)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            content = r.json()['choices'][0]['message']['content']
            break
        except requests.RequestException as e:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    if not content:
        raise ValueError('crowllm-unavailable')
    m = re.search(r'MATCH:\s*([A-J](?:\s*,\s*[A-J])+)', content)
    if not m:
        m2 = re.search(r'\{[^{}]*"match"[^{}]*\}', content, re.S)
        if not m2:
            raise ValueError('no-match: ' + content[-200:])
        return json.loads(m2.group(0))['match']
    return [s.strip() for s in m.group(1).split(',')]


def handle(data):
    img = b64img(data.get('image', ''))
    if img is None:
        return {'ok': False, 'error': 'no-image'}
    n_ref = int(data.get('order') or 0) or 3
    refs = [b64img(b) for b in (data.get('refs') or [])]
    while len(refs) < n_ref:
        refs.append(None)
    objs = find_scene_objects(img)
    if len(objs) < n_ref:
        return {'ok': False, 'error': 'few-objects', 'found': len(objs)}
    # 1) DINO embedding (terbaik, di runner GH) -> 2) silhouette IoU -> 3) AI
    method = ''
    idx = None
    try:
        picks, conf = match_by_dino(refs, objs)
        if conf >= 0.04 and all(p is not None for p in picks):
            idx, method = picks, 'dino'
    except ImportError:
        pass
    if idx is None:
        picks = match_by_shape(refs, objs)
        if all(p is not None for p in picks):
            idx, method = picks, 'silhouette_iou'
    if idx is None:
        sheet, letters = labeled_sheet(objs, refs)
        _, buf = cv2.imencode('.png', sheet)
        try:
            match = ask_ai(base64.b64encode(buf).decode(), n_ref, letters)
            idx = [letters.index(m) for m in match[:n_ref] if m in letters]
            method = 'crowllm_vl'
        except Exception as e:
            return {'ok': False, 'error': 'match-failed', 'detail': str(e)[:150],
                    'found': len(objs), 'cv_partial': picks}
    points = [[objs[i]['x'], objs[i]['y']] for i in idx]
    ok = len(points) == n_ref
    return {'ok': ok, 'want': n_ref, 'found': len(objs),
            'method': method, 'indices': idx, 'points': points,
            'answer': ';'.join(f'{x},{y}' for x, y in points),
            'debug': {'objects': [{'x': o['x'], 'y': o['y'], 'w': o['w'], 'h': o['h']} for o in objs]}}


def main():
    if '--worker' in sys.argv:
        for line in sys.stdin:
            try:
                data = json.loads(line)
                rid = data.pop('_id', None)
                out = handle(data)
                if rid is not None:
                    out['_id'] = rid
            except Exception as exc:
                out = {'ok': False, 'error': str(exc)[:200]}
            print(json.dumps(out), flush=True)
        return
    print(json.dumps(handle(json.loads(sys.stdin.read()))))


if __name__ == '__main__':
    main()
