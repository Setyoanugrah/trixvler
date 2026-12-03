import sys, json, base64, time

import cv2
import numpy as np

try:
    import cosmos_vlm as C
except Exception as e:  # pragma: no cover
    print(json.dumps({"ok": False, "error": "import-fail: %s" % (str(e)[:120])}))
    sys.exit(0)


def main():
    t0 = time.time()
    try:
        raw = sys.stdin.read()
        j = json.loads(raw or "{}")
        b64 = (j.get("image") or "").split(",", 1)[-1]
        if not b64:
            print(json.dumps({"ok": False, "error": "missing-image"}))
            return
        buf = np.frombuffer(base64.b64decode(b64), np.uint8)
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        out = C.solve_img(im)
        out["ms"] = int((time.time() - t0) * 1000)
        print(json.dumps(out))
    except Exception as e:
        print(json.dumps({"ok": False, "error": "exception: %s" % (str(e)[:160]),
                          "ms": int((time.time() - t0) * 1000)}))


if __name__ == "__main__":
    main()
