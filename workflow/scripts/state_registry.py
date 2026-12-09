#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""state_registry.py — 全项目状态机登记表（唯一权威定义）。

把分散在各 CSV / JSON / 目录约定里的隐式状态机集中声明：状态集合、终态、
推进方（哪个脚本写）、转移规则与不变量。只读校验，不改任何数据。

用法：
    python3 scripts/state_registry.py            # 全部状态机的当前分布 + 违规
    python3 scripts/state_registry.py <name>     # 只看一个状态机
    python3 scripts/state_registry.py --json     # 机器可读输出（供 agent/网页用）

新增字段状态值时必须先在本表登记，否则 check 会报 unknown state。
"""
from __future__ import annotations

import csv
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------------ 登记表
# states: {值: 含义}; '' 表示未进入该流程。terminal: 不再推进的终态。
REGISTRY = [
    {
        "name": "papers_sync_authorization",
        "file": "05_deliverables/workspace_imports/",
        "column": "(private OAuth state; use sync_papers.py status)",
        "states": {"not_configured": "尚未取得用户授权", "ready": "本地授权可用，空间成员权限仍由Papers逐次校验", "refresh_in_flight": "刷新结果尚未确认，不重放旧令牌", "reauthorization_required": "授权失效或刷新结果不确定，需重新授权", "revocation_pending": "撤销未完成，停止同步并保留撤销恢复入口"},
        "terminal": [],
        "written_by": "sync_papers.py login / access_token / logout",
        "transitions": "not_configured→ready→refresh_in_flight→ready|reauthorization_required；撤销先进入revocation_pending，成功后移除凭据",
        "invariant": "凭据只保存在仓库外私有目录；状态和回执不含device/access/refresh token；授权不等于数据校验或科学准入",
    },
    {
        "name": "papers_sync_object",
        "file": "05_deliverables/workspace_imports/sync_plan.json",
        "column": "objects[*].action",
        "states": {"present": "本地字节已通过 SHA256 与大小核验", "download": "待显式下载到隔离收件箱", "blocked_unverifiable": "原件摘要或大小缺失、非法或不一致"},
        "terminal": [],
        "written_by": "sync_papers.py plan",
        "transitions": "重新扫描后按实际远端清单和本地字节重建；pull 不把计划状态当成科学裁决",
        "invariant": "固定地区与空间；缺失项不触发删除；scientific_data_imported 保持 false",
    },
    {
        "name": "photophysics_path",
        "file": "04_models/photophysics/status.json",
        "column": "paths[*].status",
        "states": {"available":"已有可核产物；不代表光学预测完成", "partial":"只有部分证据", "missing":"尚缺输入或产物", "prepared":"已准备计算路径", "running":"样例正在执行", "gated":"求解入口可用，实际输入未齐"},
        "terminal": [],
        "written_by": "build_photophysics.prepare",
        "transitions": "随输入、计算产物与验收证据重建；运行完成不能自动升级为物理验证通过",
        "invariant": "未知条件不填默认值；无实际光谱或速率不产生材料预测",
    },
    {
        "name": "photophysics_job",
        "file": "04_models/photophysics/",
        "column": "(per-molecule run.json)",
        "states": {"prepared":"输入已生成", "running":"引擎执行中", "failed":"执行失败", "reference_complete":"参考态完成，待活性轨道审查", "multiplets_complete":"多重态数值完成，待物理验收"},
        "terminal": [],
        "written_by": "run_photophysics.py",
        "transitions": "prepared→running→failed|reference_complete→running→failed|multiplets_complete",
        "invariant": "记录源码、输入和实际引擎摘要；不得覆盖旧结果或将垂直激发隙标成发射峰",
    },
    {
        "name": "photophysics_result",
        "file": "04_models/photophysics/",
        "column": "(CLI result status)",
        "states": {"conditional_model_result":"由有来源的输入求解，尚非已验证预测", "conditional_scenario_envelope":"已评估场景范围，没有统计覆盖率"},
        "terminal": [],
        "written_by": "build_photophysics --rates / --spectrum / --range",
        "transitions": "只有完整且合法输入才写出条件性结果；独立实验校准尚未实现",
        "invariant": "结果标识与来源一同保存，不把模型输出自动提升为实测或可靠预测",
    },
    {
        "name": "pipeline_stage",
        "file": "pipeline_state.json",
        "column": "stages[*]",
        "states": {
            "ok": "指纹与产物一致，重跑 no-op",
            "drifted": "产物被改动或缺失（idem.py verify 检出）",
            "failed": "阶段记录 error 字段",
        },
        "terminal": [],
        "written_by": "idem.mark_done / mark_failed / resync",
        "transitions": "unregistered→ok(mark_done); ok→drifted(外部改动); drifted→ok(resync或重跑); *→failed(mark_failed)",
        "invariant": "ok 态要求所有登记产物 size+sha256 与记录一致",
    },
    {
        "name": "measurement_value",
        "file": "03_curated/collected/measurements.csv",
        "column": "value_status",
        "states": {
            "": "未裁决（进入人工/规则裁决池）",
            "assigned": "已归属化合物/结构，可作训练目标",
            "reported": "原文报告但尚未归属",
            "reported_bound": "原文仅给上下界",
            "reported_summary": "原文仅给汇总统计",
            "calculated": "由原数据推导（非直接报告）",
            "condition_only": "仅作条件信息，不作目标值",
            "out_of_scope": "非本征 Mn-卤素对象（掺杂宿主/异金属等）",
            "unresolvable": "无法归属（综述转载/家族级描述等）",
            "artifact": "提取伪影",
        },
        "terminal": ["assigned", "out_of_scope", "unresolvable", "artifact",
                     "condition_only", "calculated", "reported_bound",
                     "reported_summary"],
        "written_by": "extract_values* → apply_value_resolution.py / apply_phase2_review.py",
        "transitions": "''/reported→(裁决 decisions.json)→任一终态; 终态只可被新裁决显式改写",
        "invariant": "assigned 必须带 compound_id；训练集只取 assigned",
    },
    {
        "name": "sp_identity_review",
        "file": "03_curated/collected/measurements.csv",
        "column": "sp_review_status",
        "states": {
            "": "未做结构-性质身份复核",
            "verified_exact": "结构链接已精确核对",
            "needs_structure_evidence": "需补结构证据",
            "needs_phase_cif": "需对应相的 CIF",
            "multi_candidate": "多个候选归属待裁决",
            "molecular_identity_only": "只能确认分子身份",
            "altered_sample": "样品经处理已非原相",
            "secondary_source": "数值来自转引",
            "rejected_identity": "身份核验未通过",
        },
        "terminal": ["verified_exact", "rejected_identity", "secondary_source",
                     "molecular_identity_only", "altered_sample"],
        "written_by": "apply_phase2_review.py",
        "transitions": "''/needs_*/multi_candidate→verified_exact|rejected_*; 挂账态必须清零或保持证据",
        "invariant": "verified_exact 计数须与 loop_status 的 linked/verified 一致",
    },
    {
        "name": "structure_link",
        "file": "03_curated/collected/measurements.csv",
        "column": "link_status",
        "states": {
            "": "未尝试链接",
            "provided": "化合物已知、未链到结构",
            "formula_match": "按分子式匹配到结构",
            "unmatched_ok": "已尝试、确认无匹配",
            "unmatched_empty": "缺少可匹配的式子信息",
            "unmatched_unparsed": "式子无法解析",
            "unmatched_multi_component": "多组分无法唯一匹配",
        },
        "terminal": [],
        "written_by": "record_links 阶段 / 增量链接脚本",
        "transitions": "''→provided|formula_match|unmatched_*; 新结构入库后 unmatched_* 可回流重链",
        "invariant": "formula_match 不得单独作为身份核验通过的证据",
    },
    {
        "name": "rt_extraction",
        "file": "03_curated/collected/measurements.csv",
        "column": "rt_status",
        "states": {
            "": "未经精读回读",
            "assigned": "精读确认归属",
            "multi_candidate": "精读无法唯一归属",
            "needs_page_check": "需回查原文页码",
            "needs_si": "需 SI 材料",
            "out_of_scope": "精读判出范围",
            "artifact": "精读判为伪影",
            "unresolvable": "精读判无法归属",
        },
        "terminal": ["assigned", "out_of_scope", "artifact", "unresolvable"],
        "written_by": "v2/v3 精读流水线 (readthrough_*)",
        "transitions": "''→精读结论态; needs_* 为挂账，收尾时须为 0 或有记录",
        "invariant": "每批收尾 needs_page_check/needs_si/multi_candidate 计数须与挂账表一致",
    },
    {
        "name": "structure_review",
        "file": "03_curated/collected/structures.csv",
        "column": "review_status",
        "states": {
            "auto": "自动入库，未人工核身份",
            "identity_reviewed": "人工核对过论文/编号身份",
        },
        "terminal": ["identity_reviewed"],
        "written_by": "人工审核流程",
        "transitions": "auto→identity_reviewed",
        "invariant": "auto 不等于已核实；统计时必须区分",
    },
    {
        "name": "graph_quality",
        "file": "03_features/crystal_ml/structures.csv",
        "column": "quality_tier",
        "states": {
            "A": "有序、无检查警告（默认 loader 取）",
            "B": "有序但需复核几何或来源一致性（默认 loader 取）",
            "C": "无序/部分占位/过近接触，须显式处理才可用",
            "D": "无法交付完整周期图，需修复输入",
        },
        "terminal": ["A", "B", "C", "D"],
        "written_by": "build_crystal_ml_dataset.py",
        "transitions": "D→修复CIF后重建可升档; C→确定有序处理后可当 A/B 用",
        "invariant": "C 图是占位平均图，不能当确定有序构型；默认仅取 A/B",
    },
    {
        "name": "calc_admission",
        "file": "03_features/crystal_ml/calculation_admission.csv",
        "column": "dft_admission",
        "states": {
            "geometry_candidate": "几何候选；待核电荷/自旋/方法/收敛",
            "resolve_disorder": "先定有序构型或占位处理",
            "review_structure": "先核几何/组成/氢完整性",
            "repair_input": "先修 CIF/空间群/原子信息",
        },
        "terminal": [],
        "written_by": "build_crystal_ml_dataset.py",
        "transitions": "geometry_candidate→(电荷/自旋/方法核实)→量子计算输入; 其余先修复后重评",
        "invariant": "geometry_candidate ≠ 已批准计算输入",
    },
    {
        "name": "split",
        "file": "03_features/crystal_ml/splits.csv",
        "column": "default_split",
        "states": {"train": "训练", "validation": "验证", "test": "测试"},
        "terminal": ["train", "validation", "test"],
        "written_by": "build_crystal_ml_dataset.py（论文/身份/家族合组哈希约 80/10/10）",
        "transitions": "一经指派不重排；数据增删只新增记录",
        "invariant": "三份 source_doi/source_id/已知家族零重叠（audit 校验）",
    },
    {
        "name": "fetch_queue",
        "file": "05_deliverables/paper_fetch_queue.csv",
        "column": "priority",
        "states": {
            "P1": "最高优先（混合卤素/机理对照）",
            "P2": "深入机理证据",
            "P3": "常规补齐",
            "P4": "低优先",
            "downloaded": "已取得主文（literature.html 口径 1,062）",
        },
        "terminal": ["downloaded"],
        "written_by": "build_fetch_queue_xlsx.py / 渠道执行",
        "transitions": "P*→downloaded；通道未接通前全体阻塞（CHANNEL_RESUME_PLAYBOOK）",
        "invariant": "下载以原文文件存在为准，不以队列表移除为准",
    },
    {
        "name": "pdf_dedup",
        "file": "02_extracted/pdf_dedup_map.csv",
        "column": "(file location)",
        "states": {
            "live": "02_extracted/pdf_text/ 中的 survivor",
            "quarantined": "_dup_quarantine/ 中的文本级重复",
        },
        "terminal": ["quarantined"],
        "written_by": "文本去重流程",
        "transitions": "live→quarantined（检出重复）; pdf_dedup_map.csv 记 survivor 映射",
        "invariant": "pipeline_state.json 的 pdf_to_text 产物记录须与 live 集合一致（resync 维护）",
    },
    {
        "name": "viewer_boot",
        "file": "apps/viewer/app.js",
        "column": "(js runtime: bootReady/viewer)",
        "states": {
            "init": "DOM 就绪前/3Dmol 未加载检测",
            "catalog_loading": "fetch catalog.json 或读嵌入 MNBR_DATA",
            "ready": "bootReady=true，列表已渲染",
            "degraded": "3Dmol 缺失或 catalog 加载失败 → CSP banner + 仅静态列表",
            "empty": "目录无可用 CIF",
        },
        "terminal": ["ready", "degraded", "empty"],
        "written_by": "boot() / initViewer()",
        "transitions": "init→catalog_loading→ready|degraded|empty；file:// 协议下 fetch 必失败→degraded",
        "invariant": "degraded 也必须保留拖放/本地文件加载路径",
    },
    {
        "name": "viewer_load_race",
        "file": "apps/viewer/app.js",
        "column": "(js runtime: loadSeq)",
        "states": {
            "idle": "无在途请求",
            "loading": "seq=n 的 fetch 在途",
            "superseded": "seq<n 的陈旧响应（禁止写 viewer/status）",
            "loaded": "loadCifText 成功",
            "failed": "fetch/解析失败",
        },
        "terminal": ["loaded", "failed"],
        "written_by": "fetchAndLoad / loadLocalFile（loadSeq 单调令牌）",
        "transitions": "idle→loading→loaded|failed|superseded；任何新请求 loadSeq++ 使旧响应作废",
        "invariant": "最后点击者赢（last-clicked-wins），不允许最后完成者覆盖",
    },
    {
        "name": "viewer_selection",
        "file": "apps/viewer/app.js",
        "column": "(js runtime: current/active class)",
        "states": {
            "none": "current=null",
            "catalog_entry": "选中目录条目",
            "local_file": "current={id:'local'} 伪条目（无目录元数据）",
        },
        "terminal": [],
        "written_by": "showMeta / clearMetaLocal / 列表点击",
        "transitions": "none→catalog_entry|local_file；local_file 清除列表高亮",
        "invariant": "li.active 高亮与 current 必须同源更新",
    },
    {
        "name": "report_viewer_select_load",
        "file": "apps/viewer/report_viewer.js",
        "column": "(js runtime: active/request/state)",
        "states": {
            "idle": "未选记录",
            "selected": "active 已设、未加载（两阶段）",
            "fetching": "AbortController 在途",
            "loaded": "state.label/atoms 已写",
            "aborted": "新请求 abort 旧请求",
            "error": "state.error 已写",
        },
        "terminal": ["loaded", "error"],
        "written_by": "loadRecord / loadFile / loadText",
        "transitions": "idle→selected→fetching→loaded|error|aborted；file:// 协议跳过 fetch 直接提示",
        "invariant": "aborted 不得写 status；request 任意时刻最多一个在途",
    },
    {
        "name": "thumbnail_queue",
        "file": "apps/viewer/report_viewer.js",
        "column": "(js runtime: thumbnailQueue/renderVersion)",
        "states": {
            "queued": "串行 promise 链排队",
            "rendering": "离屏 3Dmol 渲染中",
            "cancelled": "stillNeeded()/renderVersion 判定过期",
            "done": "pngURI 已插入卡片",
        },
        "terminal": ["done", "cancelled"],
        "written_by": "makeThumbnail / loadThumbnails",
        "transitions": "queued→rendering→done|cancelled；renderVersion++ 作废全部在途",
        "invariant": "串行执行（不并发建 3D 上下文）；卡片断开即取消",
    },
    {
        "name": "pca_plot",
        "file": "apps/viewer/report_pca.js",
        "column": "(js runtime: initialized/pending/selected)",
        "states": {
            "uninitialized": "Plotly.newPlot 未跑",
            "rendering": "pending 链中的 plot 操作",
            "ready": "initialized=true",
        },
        "terminal": ["ready"],
        "written_by": "report_pca render chain",
        "transitions": "uninitialized→rendering→ready；所有 plot 操作串入 pending promise 链",
        "invariant": "plot 操作不得并发（Plotly.react/newPlot 串行化）",
    },
    {
        "name": "confidence_tier",
        "file": "05_deliverables/CONFIDENCE_DATABASE.csv",
        "column": "tier",
        "states": {
            "A": "有标签支撑、可直接进入验证合成",
            "B": "建议补测（发射+PLQY±寿命）后可升级",
            "C": "黑洞区：不建议投入，需先补该区域 10Dq/B 数据",
            "N/A": "超出模型域，需先用该卤素体系建标签",
        },
        "terminal": ["A"],
        "written_by": "build_confidence_db_site.py / 置信度评估流程",
        "transitions": "C→(补10Dq/B数据)→B→(补测发射/PLQY/寿命建标签)→A；N/A→(该体系建~15标签)→重新评估；window 列 (cn<=3/all-Br/其他/超出模型域) 决定升级路径",
        "invariant": "tier 是建议优先级不是性质预测；has_label 列区分有无实测支撑",
    },
    {
        "name": "synthesis_char",
        "file": "05_deliverables/SYNTHESIS_SHORTLIST.csv",
        "column": "status",
        "states": {
            "未表征": "已合成/入选但无表征",
            "部分表征": "有部分测量",
        },
        "terminal": [],
        "written_by": "候选表征跟踪",
        "transitions": "未表征→部分表征→表征完成（未来状态值需先登记）",
        "invariant": "表征进度不影响 value_status 裁决链，两链独立",
    },
    {
        "name": "emission_channel",
        "file": "03_features/green_screen/measurements.csv",
        "column": "emission_channel",
        "states": {
            "mn": "Mn 主发光",
            "ligand": "配体发光",
            "ste": "自陷激子发光",
            "mixed": "多通道总量",
            "unresolved": "归属未明确",
        },
        "terminal": ["mn", "ligand", "ste", "mixed", "unresolved"],
        "written_by": "green_screen / 通道归属裁决",
        "transitions": "归属只能由带证据的复核改写；mixed 不得拆作单通道目标",
        "invariant": "总 PLQY 不得复制给单发射带（AGENTS 10.2）",
    },
    {
        "name": "restoration_provenance",
        "file": "06_packages/RESTORATION_LOG.csv",
        "column": "method",
        "states": {
            "hardlink_md5_verified": "硬链接恢复，md5 已核",
            "copy_full_snapshot_inventory_size_matched": "快照拷贝恢复，大小已核",
            "extract_original_sample_zip_crc_verified": "原始包解出，CRC 已核",
        },
        "terminal": ["hardlink_md5_verified", "copy_full_snapshot_inventory_size_matched",
                     "extract_original_sample_zip_crc_verified"],
        "written_by": "迁移/恢复流程",
        "transitions": "一次性迁移产物，无后续转移",
        "invariant": "恢复来源、方法、校验值三要素必须齐全",
    },
    {
        "name": "site_table_widget",
        "file": "05_deliverables/dashboards/site/app.js",
        "column": "(js runtime: state{q,sortKey,dir,page,extra})",
        "states": {
            "browsing": "过滤/排序/分页中的稳态",
        },
        "terminal": [],
        "written_by": "site table widget（state 已是显式对象）",
        "transitions": "控件事件原子更新 state 后整体 render；page 自动夹取到合法页",
        "invariant": "这是项目里唯一已显式建模的状态机，可作其它 widget 的参照",
    },
    {
        "name": "verify_result",
        "file": "04_models/audits/",
        "column": "(per-run check result)",
        "states": {"PASS": "通过", "FLAG": "需人工看", "NO_CIF": "无CIF可核", "FAIL": "不通过"},
        "terminal": ["PASS", "FAIL"],
        "written_by": "verify.py / verify_handoff.py / verify_collected.py / audit_*",
        "transitions": "每批重跑覆盖；历史趋势在 pipeline_history.jsonl",
        "invariant": "收尾要求 FLAG=0；NO_CIF 为可接受常量",
    },
]


def _dist_csv(path, column):
    p = os.path.join(ROOT, path)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8-sig", newline="") as f:
        return collections.Counter(r.get(column, "") for r in csv.DictReader(f))


def check(sm):
    """返回 {distribution, unknown, stuck}；未知状态=未登记，stuck=非终态积压。"""
    path = os.path.join(ROOT, sm["file"])
    if not os.path.exists(path):
        if sm["name"] == "papers_sync_object":
            return {"distribution": {}, "unknown": [], "stuck": {}, "note": "尚未生成授权同步计划"}
        return {"error": "file missing"}
    if sm["name"] == "pipeline_stage":
        st = json.load(open(path, encoding="utf-8"))["stages"]
        dist = collections.Counter(
            "failed" if e.get("error") else "ok" for e in st.values())
        return {"distribution": dict(dist), "unknown": [], "stuck": {}}
    if sm["column"].startswith("("):  # 目录约定型，跳过逐行校验
        return {"distribution": None, "unknown": [], "stuck": {}}
    if sm['name']=='photophysics_path':
        dist=collections.Counter(r['status'] for r in json.load(open(path,encoding='utf-8'))['paths'])
    elif sm["name"] == "papers_sync_object":
        dist = collections.Counter(r["action"] for r in json.load(open(path, encoding="utf-8"))["objects"])
    else:
        dist = _dist_csv(sm["file"], sm["column"])
    if dist is None:
        return {"error": "file missing"}
    known = set(sm["states"])
    unknown = sorted(set(dist) - known)
    stuck = {k: v for k, v in dist.items()
             if k not in sm["terminal"] and k != ""}
    return {"distribution": dict(dist.most_common()), "unknown": unknown,
            "stuck": stuck}


def main():
    as_json = "--json" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    sms = [s for s in REGISTRY if not names or s["name"] in names]
    report = {s["name"]: {"file": s["file"], "column": s["column"],
                          **check(s)} for s in sms}
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    bad = 0
    for name, r in report.items():
        sm = next(s for s in REGISTRY if s["name"] == name)
        print(f"== {name}  ({r['file']} :: {r['column']})")
        if r.get("error"):
            print(f"   {r['error']}")
            continue
        if r.get("note"):
            print(f"   {r['note']}")
        if r["distribution"]:
            print("   分布:", r["distribution"])
        if r["unknown"]:
            bad += 1
            print("   ⚠ 未登记状态:", r["unknown"], "（先补 REGISTRY）")
        if r["stuck"]:
            print("   挂账(非终态):", r["stuck"])
        print(f"   推进: {sm['transitions']}")
    if bad:
        sys.exit("发现未登记状态值")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
