"""
analysis_v2.evaluation.market_assessment — 市场评估标准化程序

DIMENSION 常量版本：v2 (2026-07-02)
依据：docs/market_dimension_analysis.md 权威结论总表

变更历史：
- v2: 8维框架已从文档移除(显著负alpha t=-8.4)，DEPRECATED 细粒度化
- v1: 初始版本
"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

# ── 核心维度 (13维, 含Analyst但标记不可用) ──
DIMENSION_13: list[str] = ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator",
                           "Growth", "Leverage", "Accounting", "Liquidity",
                           "Efficiency", "CashFlow", "Analyst"]
# 弃用: 8维框架实际显著负alpha(t=-8.4), 见文档§权威结论总表§3
DIMENSION_8: list[str] = []

# ── 废弃/替代维度 (细粒度标注原因) ──
DIMENSION_DEPRECATED: dict[str, str] = {
    "Activity": "弃用: 与Theme同源(r=0.86), 稳定负alpha(-23.4bp/d), 删一个",
    "Analyst": "弃用: 数据仅286天(分析师一致预期), N不足. 已替换为PerformanceForecast(业绩预告)",
}
DIMENSION_REPLACED: dict[str, str] = {
    "Growth": "滚动窗口显著(+1.5bp熊市防御), 保留在核心池",
    "Accounting": "滚动窗口显著, 现金流表亲(r=0.74), 保留在核心池",
    "Oscillator": "可用(牛市进攻), Lag1=+0.11噪声但滚动窗口显著",
    "Leverage": "Nominal显著(-1.8bp), 与Defense重叠(防御反面), 保留",
}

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
    "DIMENSION_REPLACED",
    "INPUT_DIR", "STABLE_EVALUATION_DIR",
    "create_output_dir", "get_latest_output_dir",
]
