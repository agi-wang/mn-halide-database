#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""download_cod_pool.py — fetch the 15,963-entry Mn candidate pool from COD.

Batch mode: one curl invocation per 200 ids with --parallel (connection reuse);
plain HTTP because the TLS endpoint drops handshakes intermittently
(HANDOFF §7.7).  Resumable: existing non-empty files are skipped.
Raw staging layer: 00_raw/cod/pool_cifs/  (filtering happens in
scripts/integrate_cod_pool.py).

Usage:  python3 scripts/download_cod_pool.py [batch_size]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import glob, json, os, subprocess, sys, time

WS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
URLS = os.path.join(WS, "00_raw/cod/cod_mn_urls.txt")
OUT = os.path.join(WS, "00_raw/cod/pool_cifs")
MAN = os.path.join(WS, "00_raw/cod/pool_download_manifest.json")
URL = "http://www.crystallography.net/cod/{}.cif"


def load_ids():
    ids, seen = [], set()
    for line in open(URLS, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        cid = line if line.isdigit() else os.path.basename(line)[:-4]
        if cid.isdigit() and cid not in seen:
            seen.add(cid)
            ids.append(cid)
    return ids


def have(cid):
    p = os.path.join(OUT, cid + ".cif")
    return os.path.exists(p) and os.path.getsize(p) > 0


def batch_fetch(cids, parallel=10):
    """one curl process per batch; returns list of failed ids"""
    for cid in cids:                      # skip anything already on disk
        if have(cid):
            cids = [c for c in cids if c != cid]
    if not cids:
        return []
    cmd = ["curl", "-sS", "--fail", "--parallel", f"--parallel-max", str(parallel),
           "--max-time", "600", "--retry", "2", "--retry-delay", "1",
           "-A", "Mn-halide-dataset-expansion/1.0 (research; COD per-ID fetch)"]
    for cid in cids:
        cmd += ["-o", os.path.join(OUT, cid + ".cif"), URL.format(cid)]
    subprocess.run(cmd, capture_output=True, timeout=900)
    return [c for c in cids if not have(c)]


def main():
    batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    os.makedirs(OUT, exist_ok=True)
    ids = [c for c in load_ids() if not have(c)]
    print(f"to fetch: {len(ids)} (batch={batch_size})", flush=True)
    t0 = time.time()
    failed = []
    for b in range(0, len(ids), batch_size):
        chunk = ids[b:b + batch_size]
        miss = batch_fetch(chunk)
        failed += miss
        done = min(b + batch_size, len(ids))
        print(f"  {done}/{len(ids)}  miss={len(miss)}  ({time.time()-t0:.0f}s)", flush=True)
    if failed:                            # individual polite retry pass
        print(f"retry pass: {len(failed)}", flush=True)
        still = []
        for cid in failed:
            if batch_fetch([cid], parallel=1):
                still.append(cid)
            time.sleep(0.2)
        failed = still
    total = len(glob.glob(os.path.join(OUT, "*.cif")))
    json.dump(dict(total_ids=len(ids) + total, fetched=len(ids) - len(failed),
                   failed=len(failed), fails=failed[:200], files_on_disk=total,
                   finished=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(MAN, "w"), indent=1)
    print(f"DONE fetched={len(ids)-len(failed)} failed={len(failed)} "
          f"on_disk={total} in {time.time()-t0:.0f}s", flush=True)
    for cid in failed[:30]:
        print("  fail:", cid, flush=True)


if __name__ == "__main__":
    main()
