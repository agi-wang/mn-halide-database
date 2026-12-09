#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel driver: shard the 58 Mn clusters across N workers, then combine CSVs."""
import os, glob, csv, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dft_10dq import run_one, COLS, SRC

CLUSTDIR = os.path.join(SRC, "dft_clusters")
NWORK = 4
MAX_ATOMS = 26          # skip the 12 monsters (33-49 atoms): far too slow in-sandbox
PART = os.path.join(SRC, "dft_10dq_part{}.csv")
COMBINED = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/dft_10dq.csv')


def worker(arg):
    shard_id, files = arg
    out = PART.format(shard_id)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        for xyz in files:
            try:
                row = run_one(xyz)
            except Exception as e:
                cod = os.path.basename(xyz)
                row = dict(zip(COLS, [cod, "?", "", "", "", "", 0, 0, f"crash:{e}"]))
            w.writerow(row); f.flush()
    return shard_id, len(files)


def natoms(path):
    try:
        return int(open(path).readline().split()[0])
    except Exception:
        return 999


def main():
    files = sorted(glob.glob(os.path.join(CLUSTDIR, "*.xyz")), key=natoms)  # smallest first
    if MAX_ATOMS:
        files = [f for f in files if natoms(f) <= MAX_ATOMS]
    print(f"running {len(files)} clusters (<= {MAX_ATOMS} atoms), smallest-first", flush=True)
    shards = [files[i::NWORK] for i in range(NWORK)]   # round-robin
    with Pool(NWORK) as pool:
        for sid, n in pool.imap_unordered(worker, list(enumerate(shards))):
            print(f"shard {sid} done ({n} clusters)", flush=True)
    # combine
    rows = []
    for i in range(NWORK):
        p = PART.format(i)
        if os.path.exists(p):
            rows += list(csv.DictReader(open(p)))
    with open(COMBINED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        w.writerows(rows)
    ok = sum(1 for r in rows if r["scf_ok"] == "1")
    print(f"\ncombined {len(rows)} clusters, SCF ok={ok} -> {COMBINED}")


if __name__ == "__main__":
    main()
