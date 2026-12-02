#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Generate publication-grade single-layer 3x zoomed SVG profiling report from Ascend CSV exports.

Supports both kernel_details.csv and msprof op_summary*.csv automatically.
"""
import argparse
from collections import defaultdict
import csv
from html import escape
from pathlib import Path
from typing import Optional

import render_interactive_timeline as rit


def locate_csv(input_dir: Path) -> tuple[Path, bool]:
    """Locate a CSV and inspect its headers rather than its filename."""
    path = rit.locate_kernel_csv(input_dir)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        fields = csv.DictReader(handle).fieldnames or []
    return path, "Task Start Time(us)" in fields


def load_ops(path: Path, is_op_summary: Optional[bool] = None) -> list[dict]:
    """Use the common header-based parser; retain the legacy call signature."""
    del is_op_summary
    return rit.load_ops(path)


def merge_intervals(iv: list) -> list:
    """Merge overlapping intervals into disjoint time coverage."""
    if not iv:
        return []
    iv = sorted(iv)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def interval_len(iv: list) -> float:
    """Return the total duration of disjoint intervals."""
    return sum(e - s for s, e in iv)


def intersect_intervals(a: list, b: list) -> list:
    """Intersect two disjoint sorted interval lists."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def format_metric(value: Optional[float]) -> str:
    """Format an observed percentage, leaving missing readings explicit."""
    return "N/A" if value is None else f"{value:.1f}%"


def format_duration(stats: dict) -> str:
    """Avoid reporting missing overlap evidence as zero milliseconds."""
    return f"{stats['ov_us']/1000:.2f} ms" if stats["comm_available"] else "N/A（通信证据不可用）"


def _activity_intervals(ops, t0, t1):
    comp_iv = merge_intervals(
        [
            (max(t0, op["start"]), min(t1, op["end"]))
            for op in ops
            if op["cat"] == "compute" and op["end"] > t0 and op["start"] < t1
        ]
    )
    comm_iv = merge_intervals(
        [
            (max(t0, op["start"]), min(t1, op["end"]))
            for op in ops
            if op["cat"] == "comm" and op["end"] > t0 and op["start"] < t1
        ]
    )
    return comp_iv, comm_iv


def _weighted_activity(ops):
    mac_w = mac_sum = vec_w = vec_sum = 0.0
    for op in ops:
        if op["aic"] > 0 and op["mac"] is not None:
            mac_sum += op["mac"] * op["aic"]
            mac_w += op["aic"]
        if op["aiv"] > 0 and op["vec"] is not None:
            vec_sum += op["vec"] * op["aiv"]
            vec_w += op["aiv"]
    return (mac_sum / mac_w if mac_w > 0 else None, vec_sum / vec_w if vec_w > 0 else None)


def window_breakdown(ops: list[dict], t0: Optional[float] = None, t1: Optional[float] = None) -> dict:
    """Compute interval coverage and available task-weighted PMU metrics."""
    if not ops:
        return {}
    if t0 is None:
        t0 = ops[0]["start"]
    if t1 is None:
        t1 = max(op["end"] for op in ops)
    span = max(t1 - t0, 1.0)
    comp_iv, comm_iv = _activity_intervals(ops, t0, t1)
    ov_iv = intersect_intervals(comp_iv, comm_iv)

    comp_t, comm_t, ov_t = interval_len(comp_iv), interval_len(comm_iv), interval_len(ov_iv)
    pure_comp, pure_comm = max(0.0, comp_t - ov_t), max(0.0, comm_t - ov_t)
    free_t = max(0.0, span - pure_comp - pure_comm - ov_t)

    weighted_mac, weighted_vec = _weighted_activity(ops)

    available = ops[0].get("comm_available", any(op["cat"] == "comm" for op in ops))
    return {
        "comm_available": available,
        "span_us": span,
        "count": len(ops),
        "comp_count": sum(1 for op in ops if op["cat"] == "compute"),
        "comm_count": sum(1 for op in ops if op["cat"] == "comm"),
        "aicpu_count": sum(1 for op in ops if op["cat"] == "aicpu"),
        "pure_comp_pct": 100.0 * pure_comp / span if available else None,
        "pure_comm_pct": 100.0 * pure_comm / span if available else None,
        "overlap_pct": 100.0 * ov_t / span if available else None,
        "free_pct": 100.0 * free_t / span if available else None,
        "comm_masked_pct": (100.0 * ov_t / comm_t) if available and comm_t > 0 else None,
        "weighted_mac_pct": weighted_mac,
        "weighted_vec_pct": weighted_vec,
        "ov_iv": ov_iv,
        "ov_us": ov_t,
    }


def _median_anchor_index(ops, anchors, target_idx, min_layer_gap_us):
    cands = []
    lo = min(2, len(anchors) - 2)
    hi = max(lo + 1, len(anchors) - 2)
    for k in range(lo, hi):
        dt = ops[anchors[k + 1]]["start"] - ops[anchors[k]]["start"]
        if dt >= min_layer_gap_us:
            cands.append((dt, k))
    if cands:
        cands.sort(key=lambda x: x[0])
        med_dt = cands[len(cands) // 2][0]
        # Among layers close to median duration, pick one near target_idx
        near_med = [k for dt, k in cands if abs(dt - med_dt) <= max(med_dt * 0.15, 5000.0)]
        idx = min(near_med, key=lambda k: abs(k - min(target_idx, len(anchors) - 2)))
    else:
        idx = min(target_idx, len(anchors) - 2)
    return idx


def _layer_bounds(ops, anchors, idx, is_backward, a0):
    a1 = anchors[idx + 1] if idx + 1 < len(anchors) else len(ops) - 1
    if not is_backward:
        s_idx = a0
        for j in range(a0 - 1, max(0, a0 - 40), -1):
            if "Mhc" in ops[j]["type"] or "HcPre" in ops[j]["type"]:
                s_idx = j
                break
        e_idx = a1
        for j in range(a1 - 1, max(s_idx + 1, a1 - 40), -1):
            if "Mhc" in ops[j]["type"] or "HcPre" in ops[j]["type"]:
                e_idx = j
                break
    else:
        s_idx = max(0, a0 - 2)
        e_idx = a1
        for j in range(a1 - 1, max(s_idx + 1, a1 - 25), -1):
            if "MhcGrad" in ops[j]["type"]:
                e_idx = j + 1
                break
    return s_idx, e_idx


def pick_layer_window(
    ops: list[dict], anchor_type: str, is_backward: bool, target_idx: int, min_layer_gap_us: float = 40000.0
) -> tuple[float, float, list[dict], dict]:
    """Select a median-duration anchor window; fall back to the full input."""
    raw_anchors = [i for i, op in enumerate(ops) if op["type"] == anchor_type]
    if not raw_anchors:
        return ops[0]["start"], max(op["end"] for op in ops), ops, {
            "status": "full_sample", "reason": "锚点缺失或不足两个独立层边界", "anchor": anchor_type}
    # Cluster multiple occurrences of the same anchor inside one layer (e.g. 2x GroupedMatmul or 6x SoftmaxGrad)
    anchors = [raw_anchors[0]]
    for idx in raw_anchors[1:]:
        if ops[idx]["start"] - ops[anchors[-1]]["start"] >= min_layer_gap_us:
            anchors.append(idx)
    if len(anchors) < 2:
        return ops[0]["start"], max(op["end"] for op in ops), ops, {
            "status": "full_sample", "reason": "锚点缺失或不足两个独立层边界", "anchor": anchor_type}

    # Pick a typical (median-duration) layer among interior candidates, avoiding PP bubble outliers
    idx = _median_anchor_index(ops, anchors, target_idx, min_layer_gap_us)

    a0 = anchors[idx]
    s_idx, e_idx = _layer_bounds(ops, anchors, idx, is_backward, a0)
    t0, t1 = ops[s_idx]["start"], ops[e_idx]["start"]
    return t0, t1, [op for op in ops if op["end"] > t0 and op["start"] < t1], {
        "status": "anchor_window", "reason": "按重复锚点推定层窗，非显式层号", "anchor": anchor_type}


def window_label(selection: dict, phase: str) -> str:
    """Distinguish inferred layer windows from a full-sample fallback."""
    return f"典型{phase}层（锚点推定）" if selection["status"] == "anchor_window" else f"全采样窗口（{phase}层定位失败）"


def short_op_label(tp: str, nm: str) -> str:
    """Shorten operator names for dense labels while retaining full tooltips."""
    for prefix, short in (
        ("hcom_alltoallv_", "hcom_alltoallv"),
        ("hcom_allGather_", "hcom_allGather"),
        ("hcom_allReduce_", "hcom_allReduce"),
        ("hcom_reduceScatter_", "hcom_reduceSc…"),
    ):
        if tp == prefix:
            return short
    if "partial_rope" in nm:
        return "PartialRope"
    return (tp[:14] + "…") if len(tp) > 15 else tp


def make_tip(idx: int, op: dict, t0: float, tot_op_us: float) -> str:
    """Build escaped task details for an SVG tooltip."""
    mac_s = f"{op['mac']:.2f}%" if op["mac"] is not None else "n/a"
    vec_s = f"{op['vec']:.2f}%" if op["vec"] is not None else "n/a"
    share = 100.0 * op["dur"] / tot_op_us if tot_op_us > 0 else 0.0
    return escape(
        f"#{idx+1}  {op['type']}\n"
        f"类别 {op['cat']} · 流 s{op['stream']} · 类型 {op['core']}\n"
        f"时间 {(op['start']-t0):.1f} → {(op['end']-t0):.1f} µs（相对层窗）\n"
        f"时长 {op['dur']:.1f} µs（占算子总耗时 {share:.2f}%）\n"
        f"op_name {op['name']}\n"
        f"Task ID {op['task_id']} · 输入 \"{op['shapes'] or 'N/A'}\"\n"
        f"aic_mac_ratio×100：{mac_s}\n"
        f"aiv_vec_ratio×100：{vec_s}"
    )


def semantic_lane_color(lane: str, cat: str) -> str:
    """Basic unmistakable colors for verbal presentation: 蓝/黄/红/紫/绿/棕/灰."""
    if cat == "comm":
        return "#dc2626"  # 红
    if cat == "aicpu":
        return "#7c3aed"  # 紫
    if cat == "other":
        return "#94a3b8"
    return "#d97706" if "AI_VECTOR_CORE" in lane or "MIX_AIV" in lane else "#2563eb"


def build_step_polyline(
    segments: list[tuple[float, float, float]], y_zero: float, color: str, stroke_w: float = 1.5
) -> str:
    """Build a crisp step-function SVG polyline connecting (xs, xe, y) plateaus with vertical risers."""
    if not segments:
        return ""
    segs = sorted(segments, key=lambda s: s[0])
    pts = [f"{segs[0][0]:.2f},{y_zero:.2f}"]
    prev_x = segs[0][0]
    for xs, xe, yy in segs:
        if xs > prev_x + 1.2:
            pts.append(f"{prev_x:.2f},{y_zero:.2f}")
            pts.append(f"{xs:.2f},{y_zero:.2f}")
        elif xs < prev_x:
            xs = prev_x
        xe = max(xe, xs)
        pts.append(f"{xs:.2f},{yy:.2f}")
        pts.append(f"{xe:.2f},{yy:.2f}")
        prev_x = xe
    pts.append(f"{prev_x:.2f},{y_zero:.2f}")
    return (
        f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="{stroke_w}"'
        ' stroke-linejoin="miter"/>'
    )


PLOT_LEFT, PLOT_RIGHT = 106.0, 1104.0
PLOT_WIDTH = PLOT_RIGHT - PLOT_LEFT
UTIL_TOP, UTIL_BOTTOM = 114.0, 316.0
LANE_TOP, LANE_HEIGHT, LANE_STEP = 370.0, 21.0, 28.0
ZOOM_LANE_HEIGHT, ZOOM_LANE_STEP = 3.6, 4.6


def x_of(t: float, a: float, b: float) -> float:
    """Map a timestamp to the clipped plotting range."""
    return PLOT_LEFT + max(0.0, min(1.0, (t - a) / max(b - a, 1.0))) * PLOT_WIDTH


def _draw_summary(out, title_txt, ops, stats, tot_op_us, span):
    max_op = max(ops, key=lambda op: op["dur"])
    out.append(
        f'<text x="{PLOT_LEFT}" y="36" font-size="18.5" fill="#1b1b1b" font-weight="600">{escape(title_txt)}（本窗口总耗时'
        f" {span/1000:.2f} ms）</text>"
    )
    out.append(
        f'<text x="{PLOT_LEFT}" y="58" font-size="11" fill="#444">本窗口共执行 {stats["count"]} 次算子（计算'
        f' {stats["comp_count"]} 次 / HCCL 通信 {stats["comm_count"]} 次 / AI_CPU {stats["aicpu_count"]} 次） ·'
        f' 单次最慢算子：{escape(max_op["type"])}（{max_op["dur"]/1000:.2f} ms）</text>'
    )
    out.append(
        f'<text x="{PLOT_LEFT}" y="76" font-size="10.8" fill="#555">多条流并行累加耗时 {tot_op_us/1000:.2f} ms（因多流同时跑，'
        f"累计耗时为本窗口总耗时的 {100.0*tot_op_us/span:.1f}%） ·"
        f' 算力加权平均：MAC（矩阵）{format_metric(stats["weighted_mac_pct"])} ·'
        f' Vec（向量）{format_metric(stats["weighted_vec_pct"])}</text>'
    )
    out.append(
        f'<text x="{PLOT_LEFT}" y="102" font-size="10.5" fill="#1b1b1b" font-weight="600">① 算力忙不忙（全窗口总览，'
        "0–100%）：绿线 = 矩阵单元 MAC 利用率（越高越好） · 棕线 = 向量单元 Vec 利用率</text>"
    )

    for pct in (0, 25, 50, 75, 100):
        yy = UTIL_BOTTOM - (pct / 100.0) * (UTIL_BOTTOM - UTIL_TOP)
        out.append(
            f'<line x1="{PLOT_LEFT}" y1="{yy:.2f}" x2="{PLOT_RIGHT}" y2="{yy:.2f}"'
            f' stroke="#e6e6e6" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{PLOT_LEFT-8}" y="{yy+4:.2f}" font-size="9" fill="#1b1b1b"'
            f' text-anchor="end">{pct}%</text>'
        )

    # Free breakdown card (unified basic colors: 蓝/红/绿/灰)
    out.append(
        '<rect x="1124" y="114" width="146" height="142" fill="#fafafa" stroke="#d9d9d9" stroke-width="1" rx="3"/>'
    )
    out.append('<text x="1132" y="132" font-size="9.5" fill="#1b1b1b" font-weight="600">本窗口时间去向（共100%）</text>')
    cy = 152
    for lbl, val, col in (
        ("仅计算在跑 (蓝)", f'{format_metric(stats["pure_comp_pct"])}', "#2563eb"),
        ("仅通信在等 (红)", f'{format_metric(stats["pure_comm_pct"])}', "#dc2626"),
        ("计算∥通信 (绿)", f'{format_metric(stats["overlap_pct"])}', "#16a34a"),
        ("其余时间 (灰)", f'{format_metric(stats["free_pct"])}', "#64748b"),
    ):
        out.append(f'<text x="1132" y="{cy}" font-size="9" fill="#333">{lbl}</text>')
        out.append(
            f'<text x="1262" y="{cy}" font-size="9" fill="{col}" font-weight="600" text-anchor="end">{val}</text>'
        )
        cy += 16
    out.append('<line x1="1132" y1="214" x2="1262" y2="214" stroke="#e2e2e2" stroke-width="0.8"/>')
    out.append('<text x="1132" y="229" font-size="9" fill="#333">通信被计算盖住</text>')
    out.append(
        '<text x="1262" y="229" font-size="9" fill="#16a34a" font-weight="600"'
        f' text-anchor="end">{format_metric(stats["comm_masked_pct"])}</text>'
    )
    out.append('<text x="1132" y="246" font-size="8.3" fill="#777">数值越高说明通信掩盖越好</text>')


def _draw_activity_lines(out, ops, t0, t1):
    mac_segs_top, vec_segs_top = [], []
    for i, op in enumerate(ops):
        if op["dur"] <= 10.0:
            continue
        xs, xe = x_of(max(t0, op["start"]), t0, t1), x_of(min(t1, op["end"]), t0, t1)
        bw = max(0.8, xe - xs)
        if op["mac"] is not None and op["mac"] > 0:
            ym = UTIL_BOTTOM - (min(100.0, op["mac"]) / 100.0) * (UTIL_BOTTOM - UTIL_TOP)
            mac_segs_top.append((xs, xs + bw, ym))
        if op["vec"] is not None and op["vec"] > 0:
            yv = UTIL_BOTTOM - (min(100.0, op["vec"]) / 100.0) * (UTIL_BOTTOM - UTIL_TOP)
            vec_segs_top.append((xs, xs + bw, yv))
    if mac_segs_top:
        out.append(build_step_polyline(mac_segs_top, UTIL_BOTTOM, "#16a34a", 1.6))
    if vec_segs_top:
        out.append(build_step_polyline(vec_segs_top, UTIL_BOTTOM, "#92400e", 1.4))


def _draw_task_lanes(out, lanes, ops, t0, t1, lane_color, tips):
    out.append(
        f'<text x="{PLOT_LEFT}" y="358" font-size="10.5" fill="#1b1b1b" font-weight="600">②'
        " 各通道执行时间线（每行一条流/通道，横条越宽=耗时越长，上下对齐=同一时刻并行；悬停色块看详情）</text>"
    )
    lane_y = {ln: LANE_TOP + idx * LANE_STEP for idx, ln in enumerate(lanes)}
    for ln, yy in lane_y.items():
        out.append(
            f'<rect x="{PLOT_LEFT}" y="{yy:.1f}" width="{PLOT_WIDTH:.1f}"'
            f' height="{LANE_HEIGHT}" fill="#f7f7f7" stroke="#e6e6e6"'
            ' stroke-width="0.6"/>'
        )
        out.append(
            f'<text x="{PLOT_LEFT-8}" y="{yy+14:.1f}" font-size="9.5" fill="#1b1b1b"'
            f' text-anchor="end">{escape(ln)}</text>'
        )

    for i, op in enumerate(ops):
        if op["dur"] <= 10.0 or op["lane"] not in lane_y:
            continue
        xs, xe = x_of(max(t0, op["start"]), t0, t1), x_of(min(t1, op["end"]), t0, t1)
        bw, yy = max(0.8, xe - xs), lane_y[op["lane"]]
        out.append(
            f'<rect x="{xs:.2f}" y="{yy:.1f}" width="{bw:.2f}" height="{LANE_HEIGHT}" fill="{lane_color[op["lane"]]}"'
            f' rx="1"><title>{tips[i]}</title></rect>'
        )
        if bw >= 52:
            out.append(
                f'<text x="{xs+bw/2:.1f}" y="{yy+14:.1f}" font-size="9" fill="#ffffff" text-anchor="middle"'
                f' font-weight="600">{escape(short_op_label(op["type"], op["name"]))}</text>'
            )
    return lane_y


def _draw_small_task_summary(out, small_ops, small_us, tot_op_us, span):
    # Small ops summary card
    out.append(
        f'<rect x="1124" y="{LANE_TOP:.1f}" width="146" height="90" fill="#fafafa" stroke="#d9d9d9" stroke-width="1"'
        ' rx="3"/>'
    )
    out.append(
        f'<text x="1132" y="{LANE_TOP+17:.1f}" font-size="9.5" fill="#1b1b1b" font-weight="600">未画出的极短算子</text>'
    )
    out.append(f'<text x="1132" y="{LANE_TOP+33:.1f}" font-size="8.8" fill="#555">≤10 µs 共 {len(small_ops)} 次</text>')
    out.append(f'<text x="1132" y="{LANE_TOP+49:.1f}" font-size="8.8" fill="#555">合计 {small_us/1000:.2f} ms</text>')
    out.append(
        f'<text x="1132" y="{LANE_TOP+65:.1f}" font-size="8.8" fill="#555">占多流累计'
        f" {100.0*small_us/max(tot_op_us,1):.2f}%</text>"
    )
    out.append(
        f'<text x="1132" y="{LANE_TOP+81:.1f}" font-size="8.8" fill="#555">占本窗口跨度 {100.0*small_us/span:.2f}%</text>'
    )


def _draw_overlap_axis(out, stats, ov_title_y, ov_y, axis_y, t0, t1, span):
    # Overlap strip: title ABOVE the bar (consistent with all other sections)
    out.append(
        f'<text x="{PLOT_LEFT}" y="{ov_title_y:.1f}" font-size="10.2" fill="#1b1b1b" font-weight="600">③'
        " 计算与通信同时跑的区间（绿条 = 计算流与 HCCL 通信重叠时刻，越满越好）：共"
        f' {format_duration(stats)}（占本窗口 {format_metric(stats["overlap_pct"])}'
        f' · 盖住 {format_metric(stats["comm_masked_pct"])}'
        " 通信）</text>"
    )
    out.append(
        f'<rect x="{PLOT_LEFT}" y="{ov_y:.1f}" width="{PLOT_WIDTH:.1f}" height="10" fill="#f7f7f7" stroke="#e6e6e6"'
        ' stroke-width="0.6"/>'
    )
    out.append(
        f'<text x="{PLOT_LEFT-8}" y="{ov_y+8.5:.1f}" font-size="9" fill="#1b1b1b" text-anchor="end">并行重叠(绿)</text>'
    )
    for s, e in stats["ov_iv"]:
        xs, xe = x_of(s, t0, t1), x_of(e, t0, t1)
        out.append(f'<rect x="{xs:.2f}" y="{ov_y+1:.1f}" width="{max(1.0, xe-xs):.2f}" height="8" fill="#16a34a"/>')

    out.append(
        f'<line x1="{PLOT_LEFT}" y1="{axis_y-4:.1f}" x2="{PLOT_RIGHT}"'
        f' y2="{axis_y-4:.1f}" stroke="#bbb" stroke-width="1"/>'
    )
    for k in range(5):
        tx = PLOT_LEFT + (k / 4.0) * PLOT_WIDTH
        lbl = "0 ms" if k == 0 else f"{(k / 4.0) * (span / 1000.0):.1f} ms"
        out.append(
            f'<line x1="{tx:.1f}" y1="{axis_y-7:.1f}" x2="{tx:.1f}" y2="{axis_y-1:.1f}" stroke="#999"'
            ' stroke-width="1"/>'
        )
        out.append(f'<text x="{tx:.1f}" y="{axis_y+9:.1f}" font-size="9" fill="#444" text-anchor="middle">{lbl}</text>')
    out.append(f'<text x="{PLOT_RIGHT+14}" y="{axis_y+2:.1f}" font-size="9" fill="#666">本窗口相对时间</text>')


def _draw_zoom_tasks(out, seg_ops, s0, s1, zu_bot, zu_top, lane_y, zb_top, lanes, lane_color, tips):
    cands = []
    mac_segs, vec_segs = [], []
    for i, op in seg_ops:
        xs, xe = x_of(max(s0, op["start"]), s0, s1), x_of(min(s1, op["end"]), s0, s1)
        bw = max(0.8, xe - xs)
        if op["mac"] is not None and op["mac"] > 0:
            ym = zu_bot - (min(100.0, op["mac"]) / 100.0) * (zu_bot - zu_top)
            mac_segs.append((xs, xs + bw, ym))
        if op["vec"] is not None and op["vec"] > 0:
            yv = zu_bot - (min(100.0, op["vec"]) / 100.0) * (zu_bot - zu_top)
            vec_segs.append((xs, xs + bw, yv))
        if op["lane"] in lane_y:
            yy = zb_top + lanes.index(op["lane"]) * ZOOM_LANE_STEP
            out.append(
                f'<rect x="{xs:.2f}" y="{yy:.2f}" width="{bw:.2f}" height="{ZOOM_LANE_HEIGHT}"'
                f' fill="{lane_color[op["lane"]]}"><title>{tips[i]}</title></rect>'
            )
            vis_dur = min(s1, op["end"]) - max(s0, op["start"])
            if (
                vis_dur >= (s1 - s0) * 0.002
                or "Mhc" in op["type"]
                or "SparseFlashMla" in op["type"]
                or op["cat"] == "comm"
            ):
                cands.append((xs + bw * 0.5, vis_dur, short_op_label(op["type"], op["name"])))

    if mac_segs:
        out.append(build_step_polyline(mac_segs, zu_bot, "#16a34a", 1.5))
    if vec_segs:
        out.append(build_step_polyline(vec_segs, zu_bot, "#92400e", 1.3))
    return cands


def _draw_zoom_labels(out, cands, lbl_y):
    cands.sort(key=lambda c: -c[1])
    placed, chosen = [], []
    for cx, _vd, lbl in cands:
        if all(abs(cx - px) >= 10.5 for px in placed):
            placed.append(cx)
            chosen.append((cx, lbl))
    for cx, lbl in sorted(chosen, key=lambda c: c[0]):
        out.append(
            f'<text x="{cx:.2f}" y="{lbl_y:.2f}" font-size="8" fill="#1b1b1b" transform="rotate(90'
            f' {cx:.2f} {lbl_y:.2f})">{escape(lbl)}</text>'
        )


def _draw_legend(out, lanes, legend_y, lane_color):
    lx = PLOT_LEFT
    for ln in lanes:
        out.append(f'<rect x="{lx:.1f}" y="{legend_y-7:.1f}" width="12" height="8" fill="{lane_color[ln]}"/>')
        out.append(f'<text x="{lx+16:.1f}" y="{legend_y:.1f}" font-size="9" fill="#1b1b1b">{escape(ln)}</text>')
        lx += 126
    ly2 = legend_y + 20
    out.append(
        f'<rect x="{PLOT_LEFT}" y="{ly2-3}" width="12" height="2.2"'
        f' fill="#16a34a"/><text x="{PLOT_LEFT+16}" y="{ly2}" font-size="9"'
        ' fill="#1b1b1b">MAC 矩阵利用率 % (绿线)</text>'
    )
    out.append(
        f'<rect x="{PLOT_LEFT+185}" y="{ly2-3}" width="12" height="2.2"'
        f' fill="#92400e"/><text x="{PLOT_LEFT+201}" y="{ly2}"'
        ' font-size="9" fill="#1b1b1b">Vec 向量利用率 % (棕线)</text>'
    )
    out.append(
        f'<rect x="{PLOT_LEFT+370}" y="{ly2-4}" width="12" height="4"'
        f' fill="#16a34a"/><text x="{PLOT_LEFT+386}" y="{ly2}"'
        ' font-size="9" fill="#1b1b1b">计算与通信并行重叠 (绿条)</text>'
    )
    out.append(
        f'<text x="{PLOT_LEFT}" y="{ly2+20}" font-size="9" fill="#6b6b6b">颜色说明（全报告统一）：蓝=Cube 计算、黄=Vector'
        " 计算、红=HCCL 通信、紫=AI_CPU、绿=MAC 折线与并行重叠、棕=Vec 折线、灰=其余时间 Free。</text>"
    )


def render_svg(title_txt: str, ops: list[dict], t0: float, t1: float, stats: dict) -> str:
    """Render task lanes, sampled PMU lines and three enlarged subwindows."""
    W = 1280
    span = max(t1 - t0, 1.0)
    tot_op_us = sum(op["dur"] for op in ops)
    small_ops = [op for op in ops if op["dur"] <= 10.0]
    small_us = sum(op["dur"] for op in small_ops)

    lane_dur, lane_cat = defaultdict(float), {}
    for op in ops:
        lane_dur[op["lane"]] += op["dur"]
        lane_cat[op["lane"]] = op["cat"]
    cat_order = {"compute": 0, "comm": 1, "aicpu": 2}
    lanes = sorted(lane_dur.keys(), key=lambda ln: (cat_order.get(lane_cat[ln], 3), -lane_dur[ln]))[:7]
    lane_color = {}
    for ln in lanes:
        c = lane_cat[ln]
        lane_color[ln] = semantic_lane_color(ln, c)

    ov_title_y = LANE_TOP + len(lanes) * LANE_STEP + 16.0
    ov_y = ov_title_y + 8.0
    axis_y = ov_y + 24.0
    zoom_title_y = axis_y + 26.0
    seg_block_h = 262.0
    legend_y = zoom_title_y + 28.0 + 3 * seg_block_h + 18.0
    H = int(legend_y + 64)

    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"'
            " font-family=\"'Noto Sans CJK SC','Source Han Sans SC','DejaVu Sans',sans-serif\">"
        ),
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    _draw_summary(out, title_txt, ops, stats, tot_op_us, span)

    tips = [make_tip(i, op, t0, tot_op_us) for i, op in enumerate(ops)]
    _draw_activity_lines(out, ops, t0, t1)

    lane_y = _draw_task_lanes(out, lanes, ops, t0, t1, lane_color, tips)

    _draw_small_task_summary(out, small_ops, small_us, tot_op_us, span)

    _draw_overlap_axis(out, stats, ov_title_y, ov_y, axis_y, t0, t1, span)

    # 3x zoomed 3-segment strips
    out.append(
        f'<text x="{PLOT_LEFT}" y="{zoom_title_y:.1f}" font-size="10.5"'
        f' fill="#1b1b1b" font-weight="600">④ 全窗口切 3 段各放大 3'
        " 倍（把上方总览均分为前/中/后 3 段；每段内「折线 + 泳道细条 + 竖排算子名」上下对齐，悬停看全名）</text>"
    )
    seg_names = ("前段", "中段", "后段")
    for seg in range(3):
        s0, s1 = t0 + (seg / 3.0) * span, t0 + ((seg + 1) / 3.0) * span
        by = zoom_title_y + 24.0 + seg * seg_block_h
        seg_ops = [(i, op) for i, op in enumerate(ops) if op["end"] > s0 and op["start"] < s1 and op["dur"] > 10.0]
        out.append(
            f'<text x="{PLOT_LEFT}" y="{by:.1f}" font-size="10" fill="#1b1b1b" font-weight="600">第 {seg+1}/3'
            f" 段（{seg_names[seg]}）：{(s0-t0)/1000:.2f}–{(s1-t0)/1000:.2f} ms（横向拉宽 3 倍，含"
            f" {len(seg_ops)} 次算子）</text>"
        )
        tick_y = by + 16.0
        for k in range(5):
            tx = PLOT_LEFT + (k / 4.0) * PLOT_WIDTH
            tv = ((s0 - t0) + (k / 4.0) * (s1 - s0)) / 1000.0
            out.append(
                f'<text x="{tx:.1f}" y="{tick_y:.1f}" font-size="8.5" fill="#555" text-anchor="middle">{tv:.2f}</text>'
            )
        out.append(f'<text x="{PLOT_RIGHT+8}" y="{tick_y:.1f}" font-size="8.5" fill="#555">ms</text>')

        zu_top, zu_bot = by + 24.0, by + 128.0
        for pct in (0, 25, 50, 75, 100):
            yy = zu_bot - (pct / 100.0) * (zu_bot - zu_top)
            out.append(
                f'<line x1="{PLOT_LEFT}" y1="{yy:.1f}" x2="{PLOT_RIGHT}"'
                f' y2="{yy:.1f}" stroke="#efefef" stroke-width="0.9"/>'
            )
            out.append(
                f'<text x="{PLOT_LEFT-8}" y="{yy+3:.1f}" font-size="8.5" fill="#555"'
                f' text-anchor="end">{pct}%</text>'
            )

        zb_top = zu_bot + 6.0
        zb_mid = zb_top + (len(lanes) * ZOOM_LANE_STEP) / 2.0 + 2.0
        out.append(
            f'<text x="{PLOT_LEFT-8}" y="{zb_mid:.1f}" font-size="8.2" fill="#555"'
            f' text-anchor="end">各流条形</text>'
        )
        lbl_y = zb_top + len(lanes) * ZOOM_LANE_STEP + 11.0
        out.append(
            f'<text x="{PLOT_LEFT-8}" y="{lbl_y+14:.1f}" font-size="8.2" fill="#555"'
            f' text-anchor="end">算子短名</text>'
        )
        cands = _draw_zoom_tasks(out, seg_ops, s0, s1, zu_bot, zu_top, lane_y, zb_top, lanes, lane_color, tips)

        _draw_zoom_labels(out, cands, lbl_y)

    _draw_legend(out, lanes, legend_y, lane_color)
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    """Parse command-line inputs and write the profiling report."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Profiling directory")
    ap.add_argument("--output", type=Path, required=True, help="Output HTML path")
    ap.add_argument("--title", default="Ascend NPU 逐算子时间线报告")
    ap.add_argument("--scope", default="Rank 0 · Free 口径占比")
    ap.add_argument("--anchor-fwd", default="SparseFlashMla", help="Forward layer anchor OP Type")
    ap.add_argument("--anchor-bwd", default="SparseFlashMlaGrad", help="Backward layer anchor OP Type")
    ap.add_argument("--layer-idx", type=int, default=20, help="Target anchor index for forward layer")
    args = ap.parse_args()

    csv_path, is_op_sum = locate_csv(args.input)
    ops = load_ops(csv_path, is_op_sum)
    full = window_breakdown(ops)

    tf0, tf1, wf, selection_f = pick_layer_window(ops, args.anchor_fwd, False, args.layer_idx)
    tb0, tb1, wb, selection_b = pick_layer_window(ops, args.anchor_bwd, True, max(1, args.layer_idx // 2))
    sf = window_breakdown(wf, tf0, tf1)
    sb = window_breakdown(wb, tb0, tb1)

    label_f, label_b = window_label(selection_f, "前向"), window_label(selection_b, "反向")
    svg_f = render_svg(f"{args.title} · {label_f}", wf, tf0, tf1, sf)
    svg_b = render_svg(f"{args.title} · {label_b}", wb, tb0, tb1, sb)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(args.title)}</title>
<style>
 body{{font-family:-apple-system,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;color:#1b1b1b}}
 header{{background:#1b1b1b;color:#fff;padding:22px 32px}} header h1{{margin:0 0 6px;font-size:22px}} header p{{margin:0;color:#cfcfcf;font-size:13px}}
 .sum{{max-width:1200px;margin:20px auto 0;padding:0 16px}}
 table{{width:100%;border-collapse:collapse;background:#fff;font-size:13px;box-shadow:0 1px 3px rgba(0,0,0,.08)}}
 th,td{{padding:8px 10px;border-bottom:1px solid #e6e6e6;text-align:center}} th{{background:#2b2b2b;color:#fff}} td:first-child,th:first-child{{text-align:left}}
 a{{color:#0072B2;text-decoration:none}} a:hover{{text-decoration:underline}}
 .fig{{max-width:1280px;margin:26px auto;padding:14px;background:#fff;box-shadow:0 1px 4px rgba(0,0,0,.1);overflow-x:auto}}
 .fig h2{{font-size:17px;margin:0 0 4px}} .sub{{color:#6b6b6b;font-size:12.5px;margin:0 0 10px}} .wrap svg{{width:100%;height:auto;display:block}}
 nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;z-index:9;font-size:13px}} nav a{{margin-right:14px}}
</style></head><body>
<header><h1>{escape(args.title)}</h1><p>{escape(args.scope)}</p></header>
<nav><a href="#summary">汇总</a><a href="#fwd">1. {label_f}</a><a href="#bwd">2. {label_b}</a></nav>
<div class="sum" id="summary">
  <h2 style="font-size:16px;margin:10px 0">占比汇总（Free 口径）</h2>
  <table><thead><tr><th>窗口</th><th>算子数</th><th>纯计算</th><th>纯通信</th><th>重叠</th><th>Free</th><th>通信被掩盖</th><th>加权 MAC</th><th></th></tr></thead><tbody>
    <tr><td><b>全步采样窗</b>（{full["span_us"]/1e6:.2f}s）</td><td>{full["count"]}</td><td>{format_metric(full["pure_comp_pct"])}</td><td>{format_metric(full["pure_comm_pct"])}</td><td>{format_metric(full["overlap_pct"])}</td><td>{format_metric(full["free_pct"])}</td><td>{format_metric(full["comm_masked_pct"])}</td><td>{format_metric(full["weighted_mac_pct"])}</td><td>—</td></tr>
    <tr><td>{label_f}（{sf["span_us"]/1000:.2f} ms）</td><td>{sf["count"]}</td><td>{format_metric(sf["pure_comp_pct"])}</td><td>{format_metric(sf["pure_comm_pct"])}</td><td>{format_metric(sf["overlap_pct"])}</td><td>{format_metric(sf["free_pct"])}</td><td>{format_metric(sf["comm_masked_pct"])}</td><td>{format_metric(sf["weighted_mac_pct"])}</td><td><a href="#fwd">跳转</a></td></tr>
    <tr><td>{label_b}（{sb["span_us"]/1000:.2f} ms）</td><td>{sb["count"]}</td><td>{format_metric(sb["pure_comp_pct"])}</td><td>{format_metric(sb["pure_comm_pct"])}</td><td>{format_metric(sb["overlap_pct"])}</td><td>{format_metric(sb["free_pct"])}</td><td>{format_metric(sb["comm_masked_pct"])}</td><td>{format_metric(sb["weighted_mac_pct"])}</td><td><a href="#bwd">跳转</a></td></tr>
  </tbody></table>
</div>
<section id="fwd" class="fig"><h2>1. {label_f}</h2><p class="sub">窗口 {sf["span_us"]:.0f} µs · 纯计算 {format_metric(sf["pure_comp_pct"])} / 纯通信 {format_metric(sf["pure_comm_pct"])} / 重叠 {format_metric(sf["overlap_pct"])} / Free {format_metric(sf["free_pct"])}</p><div class="wrap">{svg_f}</div></section>
<section id="bwd" class="fig"><h2>2. {label_b}</h2><p class="sub">窗口 {sb["span_us"]:.0f} µs · 纯计算 {format_metric(sb["pure_comp_pct"])} / 纯通信 {format_metric(sb["pure_comm_pct"])} / 重叠 {format_metric(sb["overlap_pct"])} / Free {format_metric(sb["free_pct"])}</p><div class="wrap">{svg_b}</div></section>
</body></html>
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"{args.output} · full {full['count']} ops · fwd {sf['count']} ops · bwd {sb['count']} ops")


if __name__ == "__main__":
    main()
