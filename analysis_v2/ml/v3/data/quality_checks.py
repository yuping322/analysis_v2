"""数据质量校验（QC Gate）。

每个交易日入库后执行，不通过则阻断后续流程。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class QCResult:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"QCResult({status}, checks={self.checks})"


def check_primary_key_uniqueness(df: pd.DataFrame) -> tuple[bool, str]:
    """主键唯一性：(trade_date, instrument) 不重复。"""
    if "trade_date" not in df.columns or "instrument" not in df.columns:
        return False, "缺少 trade_date 或 instrument 列"
    dupes = df.duplicated(subset=["trade_date", "instrument"]).sum()
    if dupes > 0:
        return False, f"主键重复 {dupes} 行"
    return True, "主键唯一性通过"


def check_null_rates(
    df: pd.DataFrame,
    critical_cols: list[str] | None = None,
    max_null_rate: float = 0.5,
) -> tuple[bool, str]:
    """关键字段空值率检查：不超过 max_null_rate。"""
    if critical_cols is None:
        critical_cols = ["close", "volume", "future_return_1d"]

    present_cols = [c for c in critical_cols if c in df.columns]
    if not present_cols:
        return True, "无关键字段需要检查"

    null_rates = df[present_cols].isnull().mean()
    violations = null_rates[null_rates > max_null_rate]
    if not violations.empty:
        msg = "空值率超标：" + ", ".join(f"{c}={v:.1%}" for c, v in violations.items())
        return False, msg
    return True, f"空值率检查通过（阈值={max_null_rate:.0%}）"


def check_price_validity(df: pd.DataFrame) -> tuple[bool, str]:
    """价格/成交量非负检查。"""
    issues = []
    for col in ("open", "high", "low", "close"):
        if col in df.columns:
            neg = (df[col] < 0).sum()
            if neg > 0:
                issues.append(f"{col} 有 {neg} 个负值")
    if "volume" in df.columns:
        neg_vol = (df["volume"] < 0).sum()
        if neg_vol > 0:
            issues.append(f"volume 有 {neg_vol} 个负值")
    if issues:
        return False, "价格/成交量异常：" + "；".join(issues)
    return True, "价格/成交量非负检查通过"


def check_date_coverage(
    df: pd.DataFrame,
    expected_min_stocks: int = 100,
) -> tuple[bool, str]:
    """交易日覆盖率检查：每个交易日至少有 expected_min_stocks 支股票。"""
    if "trade_date" not in df.columns or "instrument" not in df.columns:
        return True, "跳过日期覆盖率检查（缺少必要列）"

    daily_counts = df.groupby("trade_date")["instrument"].nunique()
    thin_dates = daily_counts[daily_counts < expected_min_stocks]
    if not thin_dates.empty:
        msg = f"有 {len(thin_dates)} 个交易日股票数不足 {expected_min_stocks}（最少={daily_counts.min()}）"
        return False, msg
    return True, f"日期覆盖率检查通过（最少={daily_counts.min()}支/日）"


def run_quality_checks(
    df: pd.DataFrame,
    critical_cols: list[str] | None = None,
    max_null_rate: float = 0.5,
    expected_min_stocks: int = 100,
    strict: bool = False,
) -> QCResult:
    """运行全套数据质量检查。

    参数
    ----
    df : pd.DataFrame
        待检查的日频数据。
    critical_cols : list[str] | None
        关键字段列表，默认 ["close", "volume", "future_return_1d"]。
    max_null_rate : float
        关键字段最大空值率，默认 0.5。
    expected_min_stocks : int
        每日最少股票数，默认 100。
    strict : bool
        严格模式：任何检查失败都阻断流程。宽松模式：仅记录警告。

    返回
    ----
    QCResult
        包含通过状态、各项检查结果和消息。
    """
    checks_funcs = [
        ("primary_key_uniqueness", lambda: check_primary_key_uniqueness(df)),
        ("null_rates", lambda: check_null_rates(df, critical_cols, max_null_rate)),
        ("price_validity", lambda: check_price_validity(df)),
        ("date_coverage", lambda: check_date_coverage(df, expected_min_stocks)),
    ]

    checks: dict[str, bool] = {}
    messages: list[str] = []
    all_passed = True

    for name, func in checks_funcs:
        try:
            passed, msg = func()
            checks[name] = passed
            messages.append(f"[{'PASS' if passed else 'FAIL'}] {name}: {msg}")
            if not passed:
                all_passed = False
                logger.warning("QC 检查失败 [%s]: %s", name, msg)
            else:
                logger.info("QC 检查通过 [%s]: %s", name, msg)
        except Exception as e:
            checks[name] = False
            messages.append(f"[ERROR] {name}: {e}")
            all_passed = False
            logger.error("QC 检查异常 [%s]: %s", name, e)

    result = QCResult(
        passed=all_passed if strict else True, checks=checks, messages=messages
    )
    if not all_passed:
        logger.warning("数据质量检查存在问题，详见 messages")
    return result
