"""
analysis_v2.evaluation.market_assessment — 市场评估标准化程序

DIMENSION 常量版本：v3 (2026-07-02)
依据：FOUR_DIM_ASSESS_PLAN.md + factor_loader.DIMENSION_FACTOR_MAP

变更历史：
- v3: 新增 PRESET_4D / PRESET_8D / PRESET_15D 预设维度集,
      新增 factor_loader / dim_scorer / four_dim_report 模块,
      新增 DIMENSION_PRESETS 字典, 新增 PRESET_DIMENSIONS 映射
- v2: DIMENSION_DEPRECATED 移除 Growth, DIMENSION_8 保留但标记不建议
- v1: 初始版本
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent


# ── 数据发现 ──
# 统一数据发现：子模块不再各自 guess 路径
_INPUT_PATTERNS: dict[str, str] = {
    "alpha": "merged_daily_alpha.csv",
    "dim_alpha": "dim_daily_alpha.csv",
    "dim_scores": "dim_daily_scores.csv",
    "summary": "market_analysis_summary.csv",
    "state_vars": "state_variables_v1.csv",
    "state_panel": "state_panel.parquet",
    "state_preds": "state_v0_predictions.csv",
}


def discover_inputs(input_dir: Path | None = None) -> dict[str, Path]:
    """扫描 INPUT_DIR 返回可用数据文件映射。

    子模块调用此函数，不各自硬编码路径。
    """
    d = input_dir or INPUT_DIR
    found: dict[str, Path] = {}
    for key, pattern in _INPUT_PATTERNS.items():
        p = d / pattern
        if p.exists():
            found[key] = p
    return found


def verify_run_output(out_dir: Path) -> dict:
    """验证运行输出目录中是否有预期的产出文件。返回检查结果。"""
    expected = [
        "significance_summary.csv",
    ]
    results = {}
    for fname in expected:
        p = out_dir / fname
        results[fname] = {
            "exists": p.exists(),
            "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0,
        }
    return results


# ── 13 维全量 (含 Analyst 但标记不可用) ──
DIMENSION_13: list[str] = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "Activity",
    "Oscillator",
    "Growth",
    "Leverage",
    "Accounting",
    "Liquidity",
    "Efficiency",
    "CashFlow",
    "Analyst",
]

# ── 8 维框架 (文档显示显著负alpha t=-8.4, 不建议单独使用) ──
# 保留列表以兼容旧代码, 但请优先使用 DIMENSION_13
DIMENSION_8: list[str] = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "CashFlow",
    "Leverage",
    "Efficiency",
    "Liquidity",
]

# ── 废弃维度 (list, 保持接口兼容) ──
# 依据: docs/market_dimension_analysis.md 权威结论总表
# dim_significance.py 使用 DIMENSION_DEPRECATED (list) 做 isin 过滤
DIMENSION_DEPRECATED: list[str] = ["Activity", "Oscillator", "Accounting", "Analyst"]

# ── 废弃原因 (dict, 细粒度标注) ──
# 新代码如果标注原因请用此 dict
DIMENSION_DEPRECATED_REASONS: dict[str, str] = {
    "Activity": "与Theme同源(r=0.86), 稳定负alpha(-23.4bp/d)",
    "Oscillator": "Lag1=+0.11噪声, 虽滚动窗口显著但信号质量差",
    "Accounting": "与CashFlow高度相关(r=0.74), 冗余",
    "Analyst": "数据仅286天(N不足), 已替换为PerformanceForecast(业绩预告)",
}
# ── 预设维度集（用于 factor_loader 模块） ──
# 依据: evaluation/market_assessment/FOUR_DIM_ASSESS_PLAN.md §3.1
# 兼容 DIMENSION_8 / DIMENSION_13 但推荐使用新预设
PRESET_4D: list[str] = ["Defense", "Alpha", "SMB", "Theme"]
PRESET_8D: list[str] = [*list(PRESET_4D), "VolumePrice", "VolatilityRisk", "Pattern", "Flow"]
PRESET_15D: list[str] = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "VolumePrice",
    "VolatilityRisk",
    "Pattern",
    "Flow",
    "Dividend",
    "Sector",
    "CashFlow",
    "Leverage",
    "Efficiency",
    "Trend",
    "Growth",
]

PRESET_18D: list[str] = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "CashFlow",
    "Leverage",
    "Efficiency",
    "Liquidity",
    "VolumePrice",
    "VolatilityRisk",
    "Trend",
    "Pattern",
    "Dividend",
    "Growth",
    "Macro",
    "Sector",
    "Flow",
    "Analyst",
    # 25-champions 新增 3 维度 (决策 I: 直接扩 18D)
    "MacroLink",
    "ReversalShort",
    "BetaRisk",
]
PRESET_ALL: list[str] = list(PRESET_18D)
# 活跃维度预设（排除无因子数据的占位维度）
PRESET_ACTIVE: list[str] = list(PRESET_4D) + [
    "VolumePrice",
    "VolatilityRisk",
    "Pattern",
    "Flow",
    "Dividend",
    "Sector",
    "CashFlow",
    "Leverage",
    "Efficiency",
    "Growth",
    "Trend",
    "Liquidity",
    # 25-champions 新增 3 维度 (active 默认全收, 实际是否跑看 cache 检测)
    "MacroLink",
    "ReversalShort",
    "BetaRisk",
]


# 预设名称映射（用于 report 模块）
PRESET_NAMES: dict[str, str] = {
    "4d": "四维度核心（Defense/Alpha/SMB/Theme）",
    "8d": "八维度精简（4D + 量价/风险/形态/资金流）",
    "15d": "十五维度全量（含财务面占位维度，部分因子数据为空）",
    "18d": "全量维度（18 原维度 + 25-champions 新增 MacroLink/ReversalShort/BetaRisk，共 21 维度）",
    "all": "同 18d（全量 21 维度）",
    "active": "活跃维度（含 25-champions 新增 3 维度）",
}

# 预设名称 → 维度列表映射
DIMENSION_PRESETS: dict[str, list[str]] = {
    "4d": PRESET_4D,
    "8d": PRESET_8D,
    "15d": PRESET_15D,
    "18d": PRESET_18D,
    "all": PRESET_ALL,
    "active": PRESET_ACTIVE,
}


def get_preset_dimensions(preset_name: str) -> list[str]:
    """按预设名获取维度列表。"""
    name = preset_name.lower().strip()
    if name in DIMENSION_PRESETS:
        return list(DIMENSION_PRESETS[name])
    raise ValueError(
        f"Unknown preset: {preset_name}. Valid: {list(DIMENSION_PRESETS.keys())}"
    )


def list_presets() -> dict[str, str]:
    """返回 {预设名: 说明} 字典。"""
    return dict(PRESET_NAMES)


# 注意: Growth 滚动窗口显著(熊市防御+1.5bp), 不再归入废弃
#       Leverage/Liquidity 虽与 Defense/Efficiency 有重叠但保留

# ── 输入数据 (仍在 temp/ 层，历史计算产物，不移) ──
INPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "market_analysis"

# ── 输出数据 (稳定层，每次运行生成日期+随机数版本) ──
STABLE_EVALUATION_DIR = PROJECT_ROOT / "data_cache" / "evaluation"


def create_output_dir(domain: str = "market_analysis") -> Path:
    """生成 data_cache/evaluation/market_analysis/YYYYMMDD_RANDOM6/ 并自动创建。"""
    ts = datetime.now().strftime("%Y%m%d")
    uid = uuid.uuid4().hex[:6]
    run_id = f"{ts}_{uid}"
    out = STABLE_EVALUATION_DIR / domain / run_id
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_latest_output_dir(domain: str = "market_analysis") -> Path:
    """获取最新一次运行输出目录（按名称排序取最后一个）。"""
    parent = STABLE_EVALUATION_DIR / domain
    if not parent.exists():
        return parent
    dirs = (
        sorted(parent.iterdir(), key=lambda p: p.stat().st_mtime)
        if parent.exists()
        else []
    )
    return dirs[-1] if dirs else parent


__all__ = [
    "DIMENSION_8",
    "DIMENSION_13",
    "DIMENSION_DEPRECATED",
    "DIMENSION_DEPRECATED_REASONS",
    "DIMENSION_PRESETS",
    "INPUT_DIR",
    "PRESET_4D",
    "PRESET_8D",
    "PRESET_15D",
    "PRESET_18D",
    "PRESET_ACTIVE",
    "PRESET_ALL",
    "PRESET_NAMES",
    "STABLE_EVALUATION_DIR",
    "create_output_dir",
    "discover_inputs",
    "get_latest_output_dir",
    "get_preset_dimensions",
    "list_presets",
    "verify_run_output",
]
