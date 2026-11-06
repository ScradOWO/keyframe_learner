"""Fetch a deterministic, category-stratified set of open-licensed Latin fonts from Fontsource into fonts/.

Run from the repo root: python3 -I scripts/fetch_fonts.py
Each file is fonts/<category>__<id>.ttf (regular weight, normal style, latin subset).
"""
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PER_CATEGORY = {"sans-serif": 90, "serif": 70, "display": 60, "handwriting": 60, "monospace": 20}
LICENSES = {"OFL-1.1", "Apache-2.0", "Apache License, Version 2.0", "Ubuntu Font License, 1.0"}
OUT = "fonts"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "keyframe-font-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    fonts = json.loads(get("https://api.fontsource.org/v1/fonts?subsets=latin"))
    picked = []
    for cat, n in PER_CATEGORY.items():
        pool = sorted(
            (f for f in fonts if f["category"] == cat and 400 in f["weights"] and "normal" in f["styles"] and f["license"] in LICENSES),
            key=lambda f: f["id"],
        )
        step = len(pool) / n
        picked += [(cat, pool[int(i * step)]["id"]) for i in range(n)]  # evenly spaced through the sorted list
    os.makedirs(OUT, exist_ok=True)

    def fetch(item):
        cat, fid = item
        path = os.path.join(OUT, f"{cat}__{fid}.ttf")
        if os.path.exists(path):
            return "cached"
        try:
            data = get(f"https://cdn.jsdelivr.net/fontsource/fonts/{fid}@latest/latin-400-normal.ttf")
        except Exception as e:  # missing ttf for this family: skip it, report it
            return f"fail {fid}: {e}"
        if data[:4] not in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
            return f"fail {fid}: not a TTF/OTF"
        with open(path, "wb") as f:
            f.write(data)
        return "ok"

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(fetch, picked))
    fails = [r for r in res if r.startswith("fail")]
    print(f"picked {len(picked)}, ok {res.count('ok')}, cached {res.count('cached')}, failed {len(fails)}")
    for f in fails:
        print(" ", f, file=sys.stderr)


if __name__ == "__main__":
    main()
