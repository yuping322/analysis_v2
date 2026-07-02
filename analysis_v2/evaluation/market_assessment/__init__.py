"""
analysis_v2.evaluation.market_assessment — 市场评估标准化程序

DIMENSION 常量版本：v2 (2026-07-02)
依据：docs/market_dimension_analysis.md 权威结论总表

变更历史：
- v2: DIMENSION_DEPRECATED 移除 Growth (滚动窗口显著保留),
      DIMENSION_8 保留列表但标记"不建议单独使用",
      新增 DIMENSION_DEPRECATED_REASONS dict 标注原因
- v1: 初始版本
"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent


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
        results[fname] = {"exists": p.exists(), "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0}
    return results

# ── 13 维全量 (含 Analyst 但标记不可用) ──
DIMENSION_13: list[str] = ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator",
                           "Growth", "Leverage", "Accounting", "Liquidity",
                           "Efficiency", "CashFlow", "Analyst"]

# ── 8 维框架 (文档显示显著负alpha t=-8.4, 不建议单独使用) ──
# 保留列表以兼容旧代码, 但请优先使用 DIMENSION_13
DIMENSION_8: list[str] = ["Defense", "Alpha", "SMB", "Theme",
                          "CashFlow", "Leverage", "Efficiency", "Liquidity"]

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
    dirs = sorted(parent.iterdir()) if parent.exists() else []
    return dirs[-1] if dirs else parent


__all__ = [
    "DIMENSION_8", "DIMENSION_13", "DIMENSION_DEPRECATED",
    "DIMENSION_DEPRECATED_REASONS",
    "INPUT_DIR", "STABLE_EVALUATION_DIR",
    "create_output_dir", "get_latest_output_dir",
    "discover_inputs", "verify_run_output",
]
