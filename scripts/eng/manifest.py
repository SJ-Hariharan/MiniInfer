#!/usr/bin/env python3
"""Write DIR/manifest.json: every file under DIR with its size and sha256 (the manifest itself and
any *.tgz next to it are left out). Run after every stage so a killed session still has an index of
what exists and what it hashed to.

    scripts/eng/manifest.py DIR
"""
import hashlib
import json
import os
import sys
import time


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
    files = {}
    for d, _, names in os.walk(root):
        for n in sorted(names):
            p = os.path.join(d, n)
            rel = os.path.relpath(p, root)
            if rel == "manifest.json" or rel.endswith(".tgz") or os.path.islink(p):
                continue
            h = hashlib.sha256()
            try:
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        h.update(chunk)
                files[rel] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}
            except OSError as e:
                files[rel] = {"error": repr(e)}
    tmp = os.path.join(root, "manifest.json.tmp")
    json.dump({"generated_unix": int(time.time()), "files": dict(sorted(files.items()))}, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(root, "manifest.json"))
    print(f"manifest.json: {len(files)} files, {sum(f.get('bytes', 0) for f in files.values())} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
