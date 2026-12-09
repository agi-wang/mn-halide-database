#!/usr/bin/env python3
"""Bulk-download all COD Mn+Br CIFs listed in cod_mnbr_urls.txt into cod_mnbr_all/.

Concurrent with retries. Prints a JSON manifest of results.
"""
import os, sys, json, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
URLS = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '00_raw/cod/cod_mnbr_urls.txt'))
URLS = os.path.normpath(URLS)
OUT = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '01_structures/cifs'))
os.makedirs(OUT, exist_ok=True)

URL_BASE = "https://www.crystallography.net/cod/{}.cif"

def load_ids():
    ids = []
    with open(URLS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # accept either full url or bare id
            if line.isdigit():
                ids.append(line)
            else:
                base = os.path.basename(line)
                if base.endswith(".cif"):
                    ids.append(base[:-4])
    # dedupe preserve order
    seen, uniq = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i); uniq.append(i)
    return uniq

def fetch(cid, retries=4):
    url = URL_BASE.format(cid)
    dest = os.path.join(OUT, cid + ".cif")
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return cid, "cached", None
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MnBr-dataset-collector/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if not data.strip():
                raise ValueError("empty body")
            with open(dest, "wb") as w:
                w.write(data)
            return cid, "ok", len(data)
        except Exception as e:
            last = str(e)
            time.sleep(1.5 * (attempt + 1))
    return cid, "fail", last

def main():
    ids = load_ids()
    print(f"Total COD Mn+Br ids to download: {len(ids)}", flush=True)
    ok = cached = fail = 0
    fails = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(fetch, i): i for i in ids}
        done = 0
        for fut in as_completed(futs):
            cid, status, info = fut.result()
            done += 1
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                fail += 1
                fails.append((cid, info))
            if done % 100 == 0:
                print(f"  progress {done}/{len(ids)}  ok={ok} cached={cached} fail={fail}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"DONE in {time.time()-t0:.0f}s  ok={ok} cached={cached} fail={fail}", flush=True)
    if fails:
        print("FAILURES:", flush=True)
        for cid, info in fails[:50]:
            print(f"  {cid}: {info}", flush=True)
    # manifest
    man = {"total": len(ids), "ok": ok, "cached": cached, "fail": fail,
           "fails": fails, "out_dir": OUT}
    with open(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '00_raw/cod/cod_download_manifest.json'), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    print("manifest -> cod_download_manifest.json", flush=True)

if __name__ == "__main__":
    main()
