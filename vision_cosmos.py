#!/usr/bin/env python3
"""Cosmos solver entrypoint.

Order: Empero otter-alpha (raw image -> snap to CV centroids) -> Groq sheet
matcher -> bansos ensemble. Same JSON shape from all; the first ok wins.
"""
import io
import json
import os
import runpy
import sys


def main():
    raw = sys.stdin.read()
    try:
        img = (json.loads(raw).get("image") or "").split(",", 1)[-1]
    except Exception:
        img = ""
    here = os.path.dirname(os.path.abspath(__file__))
    if img and (os.environ.get("EMP_KEY") or os.environ.get("EMP_API_KEY")):
        try:
            sys.path.insert(0, here)
            import vision_cosmos_empero as e
            r = e.solve(img)
            if r and r.get("ok"):
                print(json.dumps(r))
                return
        except Exception as ex:
            sys.stderr.write("empero skip: %s\n" % str(ex)[:120])
    if img and os.environ.get("GROQ_KEY"):
        try:
            sys.path.insert(0, here)
            import vision_cosmos_groq as g
            r = g.solve(img)
            if r and r.get("ok"):
                print(json.dumps(r))
                return
        except Exception as ex:
            sys.stderr.write("groq skip: %s\n" % str(ex)[:120])
    sys.stdin = io.StringIO(raw)
    target = os.path.join(here, "vision_cosmos_bansos.py")
    try:
        runpy.run_path(target, run_name="__main__")
    except SystemExit:
        raise
    except Exception as ex:
        print(json.dumps({"ok": False, "error": "delegate-fail: %s" % (str(ex)[:160])}))


if __name__ == "__main__":
    main()
