#!/usr/bin/env python3
"""Cosmos solver entrypoint -> bansos ensemble (vision_cosmos_bansos.py).

Stdin : {"image":"<b64>"}
Stdout: {"ok":true,"pts":[[x,y],[x,y],[x,y]],"method":"vlm","votes":N,"reqs":N,"ms":ms}
"""
import json
import os
import runpy
import sys


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    target = os.path.join(here, "vision_cosmos_bansos.py")
    try:
        runpy.run_path(target, run_name="__main__")
    except SystemExit:
        raise
    except Exception as e:
        print(json.dumps({"ok": False, "error": "delegate-fail: %s" % (str(e)[:160])}))


if __name__ == "__main__":
    main()
