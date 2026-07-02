"""analysis_v2.evaluation.market_assessment — 市场评估标准化程序"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

DIMENSION_8: list[str] = ["Defense", "Alpha", "SMB", "Theme",
                          "CashFlow", "Leverage", "Efficiency", "Liquidity"]
DIMENSION_13: list[str] = ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator",
                           "Growth", "Leverage", "Accounting", "Liquidity",
                           "Efficiency", "CashFlow", "Analyst"]
DIMENSION_DEPRECATED: list[str] = ["Activity", "Oscillator", "Growth", "Accounting", "Analyst"]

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
    "INPUT_DIR", "STABLE_EVALUATION_DIR",
    "create_output_dir", "get_latest_output_dir",
]
