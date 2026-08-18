"""
analysis_v2.evaluation.pipeline.market_assessment — 标准化市场评估模块

原 evaluation/market_assessment/ 改名而来（消除与
reporting/market_assessment/ 的同名歧义：这里是编排外壳，
reporting/market_assessment/ 才是真正的计算内核）。

基于 reporting/market_assessment/ 的核心运算，提供统一的公共 API：
  - assess()         : 一键运行市场评估
  - assess_4d()      : 仅评估4个核心维度
  - assess_full()    : 评估全部注册维度
  - list_presets()   : 列出可用预设
  - get_results()    : 获取最近一次评估结果

支持预设：
  - "4d"     : 四维度核心（Defense, Alpha, SMB, Theme）
  - "8d"     : 8维度精简（4D + VolumePrice, VolatilityRisk, Pattern, Flow）
  - "15d"    : 15维度（全部有实际因子的维度）
  - "18d"    : 25-champions 后扩为 21 维度（原 18D + MacroLink/ReversalShort/BetaRisk）
  - "active" : 自动检测有实际因子的维度
  - "all"    : 同 "18d"
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def list_presets() -> dict[str, str]:
    """列出所有可用预设及其说明。"""
    return {
        "4d": "四维度核心（好公司+便宜+稳定+分红 → 防御, 趋势+信息 → 进攻, 小盘, 短线题材）",
        "8d": "八维度精简（4D + VolumePrice, VolatilityRisk, Pattern, Flow）",
        "15d": "十五维度全量（全部有实际因子的维度）",
        "18d": "全量维度（18 原维度 + 25-champions 新增 MacroLink/ReversalShort/BetaRisk，共 21 维度）",
        "active": "自动检测——仅使用有实际因子的维度",
        "all": "同 18d——全量 21 维度",
    }


def get_preset_dimensions(preset: str) -> list[str]:
    """获取预设名称对应的维度列表。"""
    from ._presets import PRESETS

    name = preset.lower().strip()
    if name in PRESETS:
        return list(PRESETS[name])
    raise ValueError(
        f"Unknown preset '{preset}'. Available: {', '.join(PRESETS.keys())}"
    )


def assess(
    preset: str | list[str] = "4d",
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    标准化市场评估入口。

    加载因子面板 → 合成维度日收益（long-short portfolio return %/d）→
    全期 t-test + FDR → 滚动窗口显著性 → 报告输出。

    Args:
        preset: 预设名 ("4d", "8d", "15d", "18d", "all", "active")
                或自定义维度名列表
        start_date: 起始日期 "YYYY-MM-DD"
        end_date:   结束日期 "YYYY-MM-DD"
        out_dir:    输出目录，None 则自动创建
        verbose:    是否打印详细日志

    Returns:
        dict with keys:
          - output_dir: 输出路径
          - dim_alpha: 维度日收益 DataFrame path
          - significance: {dim: {mean_pct, t, p, fdr_sig, ...}}
          - availability: {dim: {matched, wanted, missing}}
          - data_quality: {n_dates, n_factors, high_nan, ...}
          - market_state: 市场状态判断文本
          - elapsed_seconds: 执行时间
    """
    if isinstance(preset, str):
        from ._pipeline import get_resolved_preset

        dims = get_resolved_preset(preset)
        preset_name = preset
    else:
        dims = list(preset)
        preset_name = "custom"

    from ._pipeline import run_assessment

    return run_assessment(
        dims=dims,
        preset_name=preset_name,
        start_date=start_date,
        end_date=end_date,
        out_dir=out_dir,
        verbose=verbose,
    )


def assess_4d(
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """仅评估 4 个核心维度（Defense, Alpha, SMB, Theme）。"""
    return assess("4d", start_date, end_date, out_dir, verbose)


def assess_full(
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """评估全部注册维度（18D/ALL）。"""
    return assess("18d", start_date, end_date, out_dir, verbose)


def assess_active(
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """评估有实际因子的全部维度（自动检测）。"""
    return assess("active", start_date, end_date, out_dir, verbose)


def get_results(out_dir: Path | None = None) -> dict[str, Any] | None:
    """从最近的评估输出目录读取 result.json。"""
    # Use reporting module's get_latest_output_dir
    from analysis_v2.evaluation.reporting.market_assessment import (
        create_output_dir,
        get_latest_output_dir,
    )

    target = out_dir or get_latest_output_dir("market_analysis")
    if not target or not target.exists():
        return None

    rp = target / "result.json"
    if not rp.exists():
        return None
    with open(rp) as f:
        return json.load(f)


def print_summary(result: dict[str, Any]) -> str:
    """格式化输出评估摘要。"""
    lines = []
    lines.append("=" * 62)
    lines.append("  市场评估摘要 Market Assessment Summary")
    lines.append("=" * 62)

    sig = result.get("significance", {})
    if sig:
        lines.append("")
        lines.append("  【维度收益 long-short portfolio return】")
        lines.append(f"  {'维度':<16s} {'均值(%/d)':>10s} {'t值':>8s} {'FDR':>5s}")
        lines.append("  " + "-" * 42)
        for dim, info in sorted(sig.items()):
            fdr = "✅" if info.get("fdr_sig") else " "
            nom = "●" if info.get("nom_sig") else " "
            lines.append(
                f"  {dim:<16s} {info['mean_pct']:>+9.4f}  "
                f"{info['t']:>+7.3f}  {fdr}{nom}"
            )

    avail = result.get("availability", {})
    if avail:
        n_avail = sum(1 for v in avail.values() if v["matched"] > 0)
        n_total = len(avail)
        lines.append(f"\n  维度覆盖: {n_avail}/{n_total} 有可用因子")

    dq = result.get("data_quality", {})
    if dq:
        lines.append(
            f"  数据: {dq.get('n_total_dates', '?')}天 × "
            f"{dq.get('n_symbols_cross_section', '?')}只股票, "
            f"{dq.get('n_high_nan', '?')}个高NaN因子"
        )

    elapsed = result.get("elapsed_seconds", 0)
    lines.append(f"\n  耗时: {elapsed:.1f}s")
    lines.append(f"  输出: {result.get('output_dir', '?')}")
    lines.append("=" * 62)

    return "\n".join(lines)


__all__ = [
    "assess",
    "assess_4d",
    "assess_active",
    "assess_full",
    "get_preset_dimensions",
    "get_results",
    "list_presets",
    "print_summary",
]


# ── 数据发现快捷方式 ──
def latest_report_path() -> Path | None:
    """获取最新的 report.md 路径。"""
    from analysis_v2.evaluation.reporting.market_assessment import get_latest_output_dir

    d = get_latest_output_dir("market_analysis")
    if d and d.exists():
        rp = d / "report.md"
        return rp if rp.exists() else None
    return None


def print_latest_report(limit: int = 80) -> None:
    """打印最近的报告内容。"""
    rp = latest_report_path()
    if rp is None:
        print("未找到最近的市场评估报告")
        return
    text = rp.read_text()
    lines = text.split("\n")
    print("\n".join(lines[:limit]))
    if len(lines) > limit:
        print(f"\n... (剩余 {len(lines) - limit} 行)")
    print(f"\n完整报告: {rp}")
