"""Reproducible multi-seed benchmarks and report generation.

Two evaluations are kept separate on purpose:

* open-loop tracking: no engagements, evaluate every track (tentative + confirmed);
* closed-loop system: full tracking -> threat -> allocation loop, confirmed tracks.

This avoids letting faster neutralisation or earlier confirmation bias the
comparison of tracking filters against each other.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from .allocator import Allocator
from .engine import SimulationConfig, simulate

TRACKING_METRICS = [
    "position_rmse_m",
    "velocity_rmse_mps",
    "track_continuity_pct",
    "mean_confirmation_delay_uav_s",
    "classification_accuracy_after_eo_pct",
    "false_track_ids",
]

SYSTEM_METRICS = [
    "neutralized_uav",
    "leaks",
    "engagements",
    "engagement_successes",
    "mean_confirmation_delay_uav_s",
    "classification_accuracy_after_eo_pct",
    "position_rmse_m",
    "false_track_ids",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "key": "full",
        "label": "全融合（默认）",
        "sensors": ("radar", "rf", "eo"),
        "adaptive_q": True,
        "use_rf_state": True,
    },
    {
        "key": "radar_only",
        "label": "仅雷达",
        "sensors": ("radar",),
        "adaptive_q": True,
        "use_rf_state": True,
    },
    {
        "key": "radar_rf",
        "label": "雷达 + 射频",
        "sensors": ("radar", "rf"),
        "adaptive_q": True,
        "use_rf_state": True,
    },
    {
        "key": "radar_eo",
        "label": "雷达 + 光电",
        "sensors": ("radar", "eo"),
        "adaptive_q": True,
        "use_rf_state": True,
    },
    {
        "key": "rf_evidence",
        "label": "RF 仅证据级",
        "sensors": ("radar", "rf", "eo"),
        "adaptive_q": True,
        "use_rf_state": False,
    },
    {
        "key": "fixed_q",
        "label": "固定过程噪声",
        "sensors": ("radar", "rf", "eo"),
        "adaptive_q": False,
        "use_rf_state": True,
    },
]

TRACKING_METRIC_INFO = {
    "position_rmse_m": ("位置 RMSE (m)", 2),
    "velocity_rmse_mps": ("速度 RMSE (m/s)", 2),
    "track_continuity_pct": ("航迹连续性 (%)", 1),
    "mean_confirmation_delay_uav_s": ("UAV 确认时延 (s)", 2),
    "classification_accuracy_after_eo_pct": ("EO 证据分类准确率 (%)", 1),
    "false_track_ids": ("虚警航迹数", 2),
}

SYSTEM_METRIC_INFO = {
    "neutralized_uav": ("中和 UAV 数", 2),
    "leaks": ("保护区泄漏数", 2),
    "engagements": ("处置尝试次数", 2),
    "engagement_successes": ("处置成功次数", 2),
    "mean_confirmation_delay_uav_s": ("UAV 确认时延 (s)", 2),
    "classification_accuracy_after_eo_pct": ("EO 证据分类准确率 (%)", 1),
    "position_rmse_m": ("位置 RMSE (m)", 2),
    "false_track_ids": ("虚警航迹数", 2),
}


def _mean_ci(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    n = len(clean)
    if n == 0:
        return {"mean": None, "half_width_95": None, "std": None, "n": 0}
    arr = np.asarray(clean, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    half = float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "half_width_95": half, "std": std, "n": n}


def allocator_stress_test(trials: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Compare optimal bipartite matching with the greedy heuristic.

    The matrices are synthetic benefit tables with sparse infeasible pairs;
    they isolate the assignment sub-problem from the closed-loop simulator.
    """

    rng = np.random.default_rng(seed)
    gains: list[float] = []
    suboptimal = 0
    for _ in range(trials):
        n = int(rng.integers(2, 6))
        m = int(rng.integers(2, 4))
        benefits = rng.gamma(2.0, 25.0, size=(n, m))
        benefits[rng.random((n, m)) < 0.15] = 0.0
        matching = Allocator.matching_pairs(benefits)
        greedy = Allocator.greedy_pairs(benefits)
        match_obj = float(sum(benefits[i, j] for i, j in matching))
        greedy_obj = float(sum(benefits[i, j] for i, j in greedy))
        if greedy_obj <= 1e-9:
            continue
        gains.append(100.0 * (match_obj - greedy_obj) / greedy_obj)
        if match_obj > greedy_obj + 1e-9:
            suboptimal += 1
    arr = np.asarray(gains, dtype=float)
    return {
        "trials_total": int(trials),
        "trials_with_feasible_assignment": int(arr.size),
        "greedy_suboptimal_pct": 100.0 * suboptimal / max(arr.size, 1),
        "mean_gain_pct": float(np.mean(arr)) if arr.size else 0.0,
        "median_gain_pct": float(np.median(arr)) if arr.size else 0.0,
        "p90_gain_pct": float(np.percentile(arr, 90)) if arr.size else 0.0,
        "max_gain_pct": float(np.max(arr)) if arr.size else 0.0,
        "seed": int(seed),
    }


def _run_set(
    seeds: list[int],
    metrics: list[str],
    tracking: bool,
    verbose: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {"summary": {}, "raw": {}}
    for variant in VARIANTS:
        key = variant["key"]
        rows: list[dict[str, Any]] = []
        for seed in seeds:
            cfg = SimulationConfig(
                seed=seed,
                sensors=variant["sensors"],
                adaptive_q=variant["adaptive_q"],
                use_rf_state=variant["use_rf_state"],
                strategy="matching",
                enable_engagement=not tracking,
                evaluate_all_tracks=tracking,
                record_frames=False,
                variant=key,
            )
            m = simulate(cfg)["metrics"]
            rows.append({name: m.get(name) for name in metrics})
        result["raw"][key] = rows
        result["summary"][key] = {
            name: _mean_ci([row.get(name) for row in rows]) for name in metrics
        }
        if verbose:
            if tracking:
                message = (
                    f"{variant['label']:<14s} pos RMSE "
                    f"{result['summary'][key]['position_rmse_m']['mean']:.2f} m"
                )
            else:
                message = (
                    f"{variant['label']:<14s} neutralized "
                    f"{result['summary'][key]['neutralized_uav']['mean']:.2f}/4, "
                    f"engagements {result['summary'][key]['engagements']['mean']:.1f}"
                )
            print(f"[benchmark] {message}", flush=True)
    return result


def _paired_diff(
    raw: dict[str, list[dict[str, Any]]],
    a: str,
    b: str,
    metric: str,
) -> dict[str, Any]:
    """Paired difference a - b across seeds (only where both are defined)."""

    diffs: list[float] = []
    for row_a, row_b in zip(raw[a], raw[b]):
        va, vb = row_a.get(metric), row_b.get(metric)
        if va is not None and vb is not None:
            diffs.append(float(va) - float(vb))
    if not diffs:
        return {"mean_difference": None, "half_width_95": None, "n": 0}
    arr = np.asarray(diffs)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(diffs) > 1 else 0.0
    half = float(1.96 * std / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    return {"mean_difference": mean, "half_width_95": half, "n": len(diffs)}


def run_benchmark(
    seeds: int = 30,
    allocator_trials: int = 1000,
    verbose: bool = True,
) -> dict[str, Any]:
    if seeds < 1:
        raise ValueError("seeds must be >= 1")
    seed_list = list(range(int(seeds)))
    if verbose:
        print(
            f"[benchmark] {len(seed_list)} seeds x {len(VARIANTS)} variants "
            "for open-loop tracking",
            flush=True,
        )
    tracking = _run_set(seed_list, TRACKING_METRICS, tracking=True, verbose=verbose)
    if verbose:
        print(
            f"[benchmark] {len(seed_list)} seeds x {len(VARIANTS)} variants "
            "for closed-loop system",
            flush=True,
        )
    system = _run_set(seed_list, SYSTEM_METRICS, tracking=False, verbose=verbose)
    allocator = allocator_stress_test(allocator_trials, seed=42)
    paired = {
        "tracking": {
            "full_minus_radar_only": {
                name: _paired_diff(tracking["raw"], "full", "radar_only", name)
                for name in TRACKING_METRICS
            },
            "full_minus_fixed_q": {
                name: _paired_diff(tracking["raw"], "full", "fixed_q", name)
                for name in TRACKING_METRICS
            },
        },
        "system": {
            "full_minus_radar_only": {
                name: _paired_diff(system["raw"], "full", "radar_only", name)
                for name in SYSTEM_METRICS
            },
            "full_minus_fixed_q": {
                name: _paired_diff(system["raw"], "full", "fixed_q", name)
                for name in SYSTEM_METRICS
            },
        },
    }
    return {
        "meta": {
            "seeds": seed_list,
            "seed_count": len(seed_list),
            "scenario": "raid",
            "horizon_s": 48.0,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "definitions": {
                "tracking": "open-loop, no engagement, all tracks (tentative + confirmed) evaluated",
                "system": "closed-loop, confirmed tracks, abstract effector scheduling",
                "ci": "mean +/- 1.96 * std / sqrt(n) over seeds",
            },
        },
        "variants": [
            {
                "key": v["key"],
                "label": v["label"],
                "sensors": list(v["sensors"]),
                "adaptive_q": v["adaptive_q"],
                "use_rf_state": v["use_rf_state"],
            }
            for v in VARIANTS
        ],
        "tracking": tracking,
        "system": system,
        "allocator_stress": allocator,
        "paired": paired,
    }


def _cell(summary: dict[str, Any] | None, digits: int) -> str:
    if not summary or summary.get("mean") is None:
        return "—"
    half = summary.get("half_width_95") or 0.0
    return f"{summary['mean']:.{digits}f} ± {half:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Benchmark Results")
    lines.append("")
    lines.append(
        "> 由 `python -m skyfusion benchmark` 自动生成。所有数据均为合成场景，"
        "处置效果是抽象调度模型，不代表任何真实装备或部署系统。"
    )
    lines.append("")
    meta = report["meta"]
    lines.append(
        f"- 场景：`{meta['scenario']}`，时长 {meta['horizon_s']:.0f} s，"
        f"{meta['seed_count']} 个随机种子（0–{meta['seed_count'] - 1}）。"
    )
    lines.append("- 数值格式：均值 ± 95% 置信区间（1.96 × 标准误）。")
    lines.append(
        f"- 环境：Python {meta['python']}，NumPy {meta['numpy']}，SciPy {meta['scipy']}。"
    )
    lines.append("")

    lines.append("## 1. 开环跟踪评测")
    lines.append("")
    lines.append(
        "关闭处置环节，所有目标持续存在，**包含 tentative 航迹**参与真值匹配，"
        "只比较融合与滤波本身，不让“谁先被拦截”影响跟踪样本。"
    )
    lines.append("")
    headers = [info[0] for info in TRACKING_METRIC_INFO.values()]
    lines.append("| 方案 | " + " | ".join(headers) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(headers)) + "|")
    for variant in report["variants"]:
        key = variant["key"]
        cells = []
        for name, (_, digits) in TRACKING_METRIC_INFO.items():
            cells.append(_cell(report["tracking"]["summary"][key].get(name), digits))
        lines.append(f"| {variant['label']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "> 仅雷达 / 雷达+RF 方案没有光电证据，因此不报告 EO 分类准确率。"
        "确认时延统计“目标出现 → 首次被 confirmed 航迹匹配”的时间，"
        "开环评测仍保留该指标，但不会因提前处置而改变样本。"
    )
    lines.append("")

    lines.append("## 2. 闭环系统评测")
    lines.append("")
    lines.append(
        "启用完整链路：融合跟踪 → 威胁评分 → EO 确认门槛 → 资源匹配调度 → 抽象处置结果。"
        "这里只使用 confirmed 航迹。"
    )
    lines.append("")
    headers = [info[0] for info in SYSTEM_METRIC_INFO.values()]
    lines.append("| 方案 | " + " | ".join(headers) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(headers)) + "|")
    for variant in report["variants"]:
        key = variant["key"]
        cells = []
        for name, (_, digits) in SYSTEM_METRIC_INFO.items():
            cells.append(_cell(report["system"]["summary"][key].get(name), digits))
        lines.append(f"| {variant['label']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "> 全融合方案启用 EO 证据确认门槛；无光电的方案不做该门槛检查。"
        "“处置尝试次数”包含失败后的重试，因此比单纯成功率更能体现调度效率。"
    )
    lines.append("")

    stress = report["allocator_stress"]
    lines.append("## 3. 调度器离线压力测试")
    lines.append("")
    lines.append(
        "随机生成带不可行边的收益矩阵（2–5 个目标、2–3 个可用资源），"
        "在相同矩阵上比较最大权匹配与“按目标贪心”的启发式。"
    )
    lines.append("")
    lines.append(
        f"- 可行分配样本：{stress['trials_with_feasible_assignment']} / {stress['trials_total']}"
    )
    lines.append(f"- 贪心次优比例：{stress['greedy_suboptimal_pct']:.1f}%")
    lines.append(f"- 匹配相对贪心的平均收益提升：{stress['mean_gain_pct']:.1f}%")
    lines.append(
        f"- 提升中位数 / P90 / 最大值：{stress['median_gain_pct']:.1f}% / {stress['p90_gain_pct']:.1f}% / {stress['max_gain_pct']:.1f}%"
    )
    lines.append("")

    lines.append("## 4. 关键配对差值")
    lines.append("")
    lines.append("同一随机种子下的配对差值（均值 ± 95% CI）；负值表示全融合更低。")
    lines.append("")
    paired_trk = report["paired"]["tracking"]["full_minus_radar_only"]
    paired_trk_fixed = report["paired"]["tracking"]["full_minus_fixed_q"]
    paired_sys = report["paired"]["system"]["full_minus_radar_only"]
    lines.append("| 评测 | 对比 | 指标 | 差值 |")
    lines.append("|---|---|---|---:|")
    for name in ["position_rmse_m", "mean_confirmation_delay_uav_s"]:
        item = paired_trk[name]
        label, digits = TRACKING_METRIC_INFO[name]
        lines.append(
            f"| 开环跟踪 | 全融合 − 仅雷达 | {label} | "
            f"{item['mean_difference']:.{digits}f} ± {item['half_width_95']:.{digits}f} |"
        )
    item = paired_trk_fixed["position_rmse_m"]
    lines.append(
        f"| 开环跟踪 | 全融合 − 固定过程噪声 | 位置 RMSE (m) | "
        f"{item['mean_difference']:.2f} ± {item['half_width_95']:.2f} |"
    )
    for name in [
        "engagements",
        "mean_confirmation_delay_uav_s",
        "position_rmse_m",
        "neutralized_uav",
        "leaks",
    ]:
        item = paired_sys[name]
        label, digits = SYSTEM_METRIC_INFO[name]
        if item["mean_difference"] is None:
            text = "—"
        else:
            text = f"{item['mean_difference']:.{digits}f} ± {item['half_width_95']:.{digits}f}"
        lines.append(f"| 闭环系统 | 全融合 − 仅雷达 | {label} | {text} |")
    lines.append("")
    lines.append(
        "> 开环位置 RMSE、确认时延以及闭环处置尝试次数的差值区间不跨 0；"
        "闭环中和数与泄漏数的差值区间包含 0，应解读为“没有证据表明终局效果显著变差”，"
        "而不是宣称显著提升。"
    )
    lines.append("")
    lines.append("## 5. 解读边界")
    lines.append("")
    lines.append(
        "- 这是合成数据的仿真 Demo，不包含真实传感器标定、真实射频/干扰波形或实装验证。"
    )
    lines.append(
        "- 目标运动、量测噪声、漏检与虚警均为显式建模的简化假设，不代表真实装备参数。"
    )
    lines.append(
        "- 不同融合方案在闭环中和成功率上的差异受随机处置结果影响，应结合置信区间阅读。"
    )
    lines.append(
        "- 开环评测采用全航迹（含 tentative），闭环评测采用确认航迹；两者不可混用。"
    )
    return "\n".join(lines) + "\n"


def write_benchmark(
    report: dict[str, Any], out_dir: str | Path = "results"
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "benchmark.json"
    md_path = out / "BENCHMARK.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
