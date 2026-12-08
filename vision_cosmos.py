#!/usr/bin/env python3
"""Cosmos solver entrypoint.

Order: Groq vision (CV-shortlist sheet) -> pure OpenCV Hu moments -> bansos
ensemble. Every step returns the same JSON shape; the first ok wins.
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
    if img and os.environ.get("GROQ_KEY"):
        try:
            sys.path.insert(0, here)
            import vision_cosmos_groq as g
            r = g.solve(img)
            if r and r.get("ok"):
                print(json.dumps(r))
                return
        except Exception as e:
            sys.stderr.write("groq skip: %s\n" % str(e)[:120])
    if img:
        try:
            sys.path.insert(0, here)
            import vision_cosmos_cv as c
            r = c.solve(img)
            if r and r.get("ok"):
                print(json.dumps(r))
                return
        except Exception as e:
            sys.stderr.write("cv skip: %s\n" % str(e)[:120])
    sys.stdin = io.StringIO(raw)
    target = os.path.join(here, "vision_cosmos_bansos.py")
    try:
        runpy.run_path(target, run_name="__main__")
    except SystemExit:
        raise
    except Exception as e:
        print(json.dumps({"ok": False, "error": "delegate-fail: %s" % (str(e)[:160])}))


if __name__ == "__main__":
    main()
