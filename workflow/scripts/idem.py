#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""idem.py — 全项目幂等内核。

设计原则
--------
1. **同输入 → 同字节**：产物只由「输入文件内容 + 脚本内容」决定，不掺时间戳、不掺随机、
   不掺文件系统遍历顺序。
2. **可跳过**：每个阶段在 `pipeline_state.json` 里记下自己的指纹；指纹与产物都还在，
   重跑就是 no-op（`should_skip()` 返回 True）。
3. **不可半写**：所有落盘走 `atomic_write_*`（同目录 tmp + os.replace），中途崩溃不会
   留下半个文件，重跑仍是干净的。
4. **不误伤下游**：`guard_dependents()` 在覆盖会破坏精读映射的表之前拦住。

用法
----
    from idem import fingerprint, should_skip, mark_done, write_csv, seed_everything

    fp = fingerprint(INPUTS, extra=[__file__])
    if should_skip("extract_values", fp, OUTPUTS) and not force:
        print("skip (up-to-date)"); return
    ...
    write_csv(df, OUT, sort_by=["pdf", "page"])
    mark_done("extract_values", fp, OUTPUTS)

命令行自查：
    python scripts/idem.py status        # 列出所有阶段状态
    python scripts/idem.py verify        # 校验记录中的产物是否还在且未变
    python scripts/idem.py resync        # 确认增量改动后重记产物签名（缺失项自动剔除）
    python scripts/idem.py log-run       # 把本次 verify 结果追加进历史日志（反馈闭环）
    python scripts/idem.py history [N]   # 查看最近 N 次运行记录与差异
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import io
import json
import os
import random
import sys
import time
from datetime import datetime

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_PATH = os.path.join(WS, "pipeline_state.json")
SEED = 20261020
STATE_VERSION = 1


# ------------------------------------------------------------------ 指纹
def expand(paths) -> list[str]:
    """把 str / Path / 列表 / glob 统一展平成绝对文件路径列表（排序、去重、只留文件）。"""
    if paths is None:
        return []
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    out = []
    for p in paths:
        p = os.path.abspath(str(p))
        if any(ch in p for ch in "*?["):
            out.extend(glob.glob(p, recursive=True))
        elif os.path.isdir(p):
            for root, _dirs, files in os.walk(p):
                out.extend(os.path.join(root, f) for f in files)
        else:
            out.append(p)
    out = [p for p in out if os.path.isfile(p)]
    return sorted(set(out))


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fingerprint(inputs, extra=None) -> str:
    """输入文件内容 + 额外字符串（一般传 __file__）的合并指纹。

    只哈希文件内容，不哈希 mtime / 路径时间 —— 复制粘贴目录不会改变指纹。
    """
    h = hashlib.sha256()
    for p in expand(inputs):
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(p).encode("ascii"))
        h.update(b"\0")
    for e in (extra or []):
        h.update(str(e).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:32]


def quick_sig(inputs) -> str:
    """轻量输入签名：文件名 + 大小 + mtime，不读内容。

    给「输入是上千个大文件」的阶段用（哈希 1.6 GB PDF 不值得）。只要没有文件被
    增删改，签名就不变；内容变了但大小和 mtime 都没变属于人为伪造，不在防护范围。
    """
    h = hashlib.sha256()
    for p in expand(inputs):
        st = os.stat(p)
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(b"|%d|%d\0" % (st.st_size, int(st.st_mtime)))
    return h.hexdigest()[:32]


def output_sig(outputs) -> dict:
    """产物签名：相对路径 → {size, sha256}。用于校验产物是否被外部改动。"""
    sig = {}
    for p in expand(outputs):
        rel = os.path.relpath(p, WS).replace(os.sep, "/")
        sig[rel] = {"size": os.path.getsize(p), "sha256": sha256_file(p)}
    return sig


# ------------------------------------------------------------------ 原子写
def atomic_write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = os.path.abspath(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: str, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


@contextlib.contextmanager
def atomic_text(path: str, encoding: str = "utf-8", newline: str = ""):
    """替换 open(path, "w") 的上下文管理器：写临时文件，成功后原子改名。

    失败时删掉临时文件，不会留下半个产物 —— 重跑仍然是干净的。
    """
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    f = open(tmp, "w", encoding=encoding, newline=newline)
    try:
        yield f
        f.flush()
        os.fsync(f.fileno())
        f.close()
        os.replace(tmp, path)
    except BaseException:
        try:
            f.close()
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        raise


@contextlib.contextmanager
def atomic_bin(path: str):
    """二进制版 atomic_text。"""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    f = open(tmp, "wb")
    try:
        yield f
        f.flush()
        os.fsync(f.fileno())
        f.close()
        os.replace(tmp, path)
    except BaseException:
        try:
            f.close()
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        raise


def write_csv(df, path: str, sort_by=None, **kw) -> None:
    """确定性 CSV：LF 行尾、可选行排序、无 BOM。同输入必得同字节。"""
    if sort_by:
        df = df.sort_values(sort_by, kind="mergesort").reset_index(drop=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n", **kw)
    atomic_write_text(path, buf.getvalue())


def write_json(obj, path: str, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent,
                                       sort_keys=False) + "\n")


# ------------------------------------------------------------------ 状态机
def load_state(path: str = STATE_PATH) -> dict:
    if not os.path.exists(path):
        return {"version": STATE_VERSION, "stages": {}}
    try:
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
    except Exception:
        return {"version": STATE_VERSION, "stages": {}}
    s.setdefault("version", STATE_VERSION)
    s.setdefault("stages", {})
    return s


def save_state(state: dict, path: str = STATE_PATH) -> None:
    write_json(state, path)


def stage_entry(name: str, path: str = STATE_PATH) -> dict:
    return load_state(path)["stages"].get(name, {})


def should_skip(name: str, fp: str, outputs, state_path: str = STATE_PATH) -> bool:
    """指纹一致 + 产物齐全时返回 True（本次重跑无需做任何事）。"""
    e = stage_entry(name, state_path)
    if not e or e.get("fingerprint") != fp:
        return False
    rec = e.get("outputs", {})
    if not rec:
        return False
    for rel, meta in rec.items():
        p = os.path.join(WS, rel)
        if not os.path.isfile(p):
            return False
        if os.path.getsize(p) != meta.get("size"):
            return False
    return True


def mark_done(name: str, fp: str, outputs, note: str = "",
              state_path: str = STATE_PATH) -> None:
    state = load_state(state_path)
    state["stages"][name] = {
        "fingerprint": fp,
        "outputs": output_sig(outputs),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "note": note,
    }
    save_state(state, state_path)


def mark_failed(name: str, err: str, state_path: str = STATE_PATH) -> None:
    state = load_state(state_path)
    e = state["stages"].get(name, {})
    e["error"] = str(err)[:500]
    e["failed_at"] = datetime.now().isoformat(timespec="seconds")
    state["stages"][name] = e
    save_state(state, state_path)


def verify_state(state_path: str = STATE_PATH) -> list[tuple[str, str]]:
    """逐阶段核对记录的产物：缺失 / 大小不符 / 内容变了。"""
    bad = []
    for name, e in sorted(load_state(state_path)["stages"].items()):
        for rel, meta in (e.get("outputs") or {}).items():
            p = os.path.join(WS, rel)
            if not os.path.isfile(p):
                bad.append((name, f"缺失 {rel}"))
            elif os.path.getsize(p) != meta["size"]:
                bad.append((name, f"大小变化 {rel}"))
            elif sha256_file(p) != meta["sha256"]:
                bad.append((name, f"内容变化 {rel}"))
    return bad


# ------------------------------------------------------------------ 随机
def seed_everything(seed: int = SEED) -> int:
    """统一随机种子：random / numpy / PYTHONHASHSEED 可控部分。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
    except Exception:
        pass
    return seed


# ------------------------------------------------------------------ 下游保护
def count_reading_packages(ws: str = WS) -> int:
    return len(glob.glob(os.path.join(
        ws, "03_curated/collected/pilot_readthrough/packages/P*.json")))


def guard_dependents(reason: str, allow: bool, ws: str = WS) -> bool:
    """覆盖会破坏精读映射的表之前调用。allow=False 时若有精读包就直接退出。"""
    n = count_reading_packages(ws)
    if allow or n == 0:
        return True
    sys.stderr.write(
        "\n[拒绝执行] %s\n"
        "  当前存在 %d 个精读包，其 measurement_id 与 compound 指派依赖现有数据表。\n"
        "  全量重建会重新编号，导致 %d 个包的结论全部失联。\n"
        "  可选做法：\n"
        "    1) 走增量脚本（extract_values_incremental.py / ingest_measurements_incremental.py）\n"
        "    2) 确认要重建，加 --force-renumber 并自行承担重跑精读的代价\n\n"
        % (reason, n, n))
    return False


# ------------------------------------------------------------------ 自查 CLI
def _cmd_status() -> None:
    state = load_state()
    stages = state["stages"]
    if not stages:
        print("pipeline_state.json 为空（尚未有阶段登记）")
        return
    print(f"{'阶段':<38}{'状态':<10}{'产物':<6}完成时间")
    print("-" * 88)
    for name, e in sorted(stages.items()):
        st = "FAILED" if e.get("error") else "ok"
        print(f"{name:<38}{st:<10}{len(e.get('outputs') or {}):<6}{e.get('finished_at','')}")
        if e.get("error"):
            print(f"    错误: {e['error'][:120]}")


def _cmd_verify() -> int:
    bad = verify_state()
    if not bad:
        print(f"pipeline_state.json 校验通过：所有登记产物与其指纹一致")
        return 0
    for name, msg in bad:
        print(f"[{name}] {msg}")
    print(f"共 {len(bad)} 处不一致（确认是预期改动后跑 `idem.py resync` 重记基线）")
    return 1


# ------------------------------------------------------------------ 反馈闭环（RSI）
HISTORY_PATH = os.path.join(WS, "04_models/audits/pipeline_history.jsonl")


def _cmd_resync() -> None:
    """把每个阶段的产物记录重记为当前磁盘实况。

    用于增量脚本改过表、重复文件被隔离等「预期变化」之后：逐阶段重算
    output_sig，报告保留/更新/剔除数量。不判好坏，只让下一次 verify 的
    diff 重新有意义 —— 是否该 resync 由人确认。
    """
    state = load_state()
    total_updated = total_dropped = 0
    for name, e in sorted(state["stages"].items()):
        rec = e.get("outputs") or {}
        if not rec:
            continue
        new_sig = {}
        updated = dropped = 0
        for rel in rec:
            p = os.path.join(WS, rel)
            if not os.path.isfile(p):
                dropped += 1
                continue
            meta = {"size": os.path.getsize(p), "sha256": sha256_file(p)}
            if meta != rec[rel]:
                updated += 1
            new_sig[rel] = meta
        if dropped or updated:
            e["outputs"] = new_sig
            e["resynced_at"] = datetime.now().isoformat(timespec="seconds")
            total_updated += updated
            total_dropped += dropped
            print(f"[{name}] 更新 {updated} 项，剔除缺失 {dropped} 项")
    save_state(state)
    if not (total_updated or total_dropped):
        print("无需 resync：所有登记产物与磁盘一致")
    else:
        print(f"resync 完成：共更新 {total_updated} 项、剔除 {total_dropped} 项；"
              f"基线已重记，下次 verify 只报新漂移")


def _history_append(entry: dict, path: str = HISTORY_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def _history_read(path: str = HISTORY_PATH) -> list:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def _snapshot() -> dict:
    """一次运行的可比较快照：verify 结果 + 每阶段产物数/错误。"""
    state = load_state()
    bad = verify_state()
    return {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "inconsistent": len(bad),
        "stages": {
            name: {
                "outputs": len(e.get("outputs") or {}),
                "error": bool(e.get("error")),
            }
            for name, e in sorted(state["stages"].items())
        },
        "bad": [f"{n}: {m}" for n, m in bad],
    }


def _cmd_logrun() -> None:
    note = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else ""
    snap = _snapshot()
    snap["note"] = note
    _history_append(snap)
    prev = _history_read()[:-1]
    print(f"已记录运行快照 → {HISTORY_PATH}"
          + (f"（note: {note}）" if note else ""))
    if prev:
        d = snap["inconsistent"] - prev[-1]["inconsistent"]
        trend = "改善" if d < 0 else ("恶化" if d > 0 else "持平")
        print(f"对比上次（{prev[-1]['ts']}）：不一致 {prev[-1]['inconsistent']} → "
              f"{snap['inconsistent']}（{trend}）")


def _cmd_history() -> None:
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    entries = _history_read()[-n:]
    if not entries:
        print("无历史记录（先跑 `idem.py log-run`）")
        return
    print(f"{'时间':<20}{'不一致':<8}{'阶段数':<8}备注")
    print("-" * 72)
    prev = None
    for e in entries:
        delta = "" if prev is None else f"{e['inconsistent'] - prev:+d}"
        print(f"{e['ts']:<20}{e['inconsistent']:<8}{len(e.get('stages') or {}):<8}"
              f"{delta:>6}  {e.get('note', '')}")
        prev = e["inconsistent"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        _cmd_status()
    elif cmd == "verify":
        raise SystemExit(_cmd_verify())
    elif cmd == "resync":
        _cmd_resync()
    elif cmd == "log-run":
        _cmd_logrun()
    elif cmd == "history":
        _cmd_history()
    else:
        print(__doc__)
