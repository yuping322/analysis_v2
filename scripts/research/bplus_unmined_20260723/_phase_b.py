"""Phase B 共用工具 — IC/IR/FDR 重评 + IS/OOS 切分。

对应方案: docs/research/bplus_unmined_directions_20260723.md §1.1 §1.2

提供:
  - forward_returns(close_panel, [5, 10]) -> dict[days -> panel]
  - eval_factor_ic(factor_panel, returns_panel, is_end, oos_end) -> 多窗口 IC 摘要
  - bh_fdr(pvalues) -> DataFrame (BH q-values + 显著标记)
  - apply_phase_b_kill(ic_full, ic_is, ic_oos) -> verdict (pass / kill / borderline)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp


# ── 前向收益 ──────────────────────────────────────────────────────────
def forward_returns(
    close: pd.DataFrame, horizons: list[int]
) -> dict[int, pd.DataFrame]:
    """close.shift(-h) / close - 1. 缺失最后 h 行。

    Args:
        close: date×symbol 收盘价面板
        horizons: 持有期列表 (交易日), e.g. [5, 10]
    Returns:
        dict[h -> pd.DataFrame(date×symbol)]; NaN 表示无法计算的尾部
    """
    out: dict[int, pd.DataFrame] = {}
    for h in horizons:
        # close.shift(-h) 给出 h 日后价格; 除以 close 得到 forward return
        fwd = close.shift(-h) / close - 1.0
        out[h] = fwd
    return out


# ── 截面 IC (逐日 Spearman) ──────────────────────────────────────────
def daily_ic(
    factor: pd.DataFrame, returns: pd.DataFrame, min_obs: int = 30
) -> pd.Series:
    """逐日截面 Spearman IC, 返回日期 Series."""
    common = factor.index.intersection(returns.index)
    factor = factor.loc[common]
    returns = returns.loc[common]
    rhos: list[float] = []
    dates: list = []
    for dt in common:
        a = factor.loc[dt].dropna()
        b = returns.loc[dt].dropna()
        sym = a.index.intersection(b.index)
        if len(sym) < min_obs:
            rhos.append(np.nan)
            dates.append(dt)
            continue
        x = a.loc[sym].values
        y = b.loc[sym].values
        if np.std(x) == 0 or np.std(y) == 0:
            rhos.append(np.nan)
            dates.append(dt)
            continue
        rho, _ = spearmanr(x, y)
        rhos.append(rho if np.isfinite(rho) else np.nan)
        dates.append(dt)
    return pd.Series(rhos, index=pd.DatetimeIndex(dates), name="ic")


def ic_summary(ic_series: pd.Series) -> dict[str, float]:
    """IC 序列摘要: mean / std / t_stat / ir / pos_pct / n."""
    s = ic_series.dropna()
    n = len(s)
    if n < 5:
        return {
            "n": n,
            "mean": float("nan"),
            "std": float("nan"),
            "t_stat": float("nan"),
            "ir": float("nan"),
            "pos_pct": float("nan"),
        }
    m = float(s.mean())
    sd = float(s.std(ddof=1))
    t = m / (sd / np.sqrt(n)) if sd > 0 else float("nan")
    ir = m / sd if sd > 0 else float("nan")
    pos_pct = float((s > 0).mean())
    return {
        "n": int(n),
        "mean": m,
        "std": sd,
        "t_stat": float(t),
        "ir": float(ir),
        "pos_pct": pos_pct,
    }


# ── BH FDR 校正 ──────────────────────────────────────────────────────
def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR 校正, 返回 q-values."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    valid = np.isfinite(p)
    p = p[valid]
    n = len(p)
    if n == 0:
        return out
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    # 从尾到头保证单调
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    adjusted = np.empty(n)
    adjusted[order] = q
    out[valid] = adjusted
    return out


def is_significant_at(pvalue: float, qvalue: float, alpha: float = 0.05) -> bool:
    return (qvalue <= alpha) and (pvalue <= alpha)


# ── IS/OOS 切分 + Phase B 评估 ──────────────────────────────────────
@dataclass
class PhaseBResult:
    factor: str
    horizon: int
    full: dict[str, float]
    is_: dict[str, float]
    oos: dict[str, float]
    rolling_ir: dict[str, float]
    pvalue_oos: float
    qvalue_oos: float | None
    is_oos_sign_aligned: bool
    verdict: str
    kill_reason: str


def evaluate_phase_b(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    is_end: str,
    oos_end: str,
    factor_name: str,
    horizon: int,
    ic_min: float = 0.02,
) -> PhaseBResult:
    """对一个 (factor × horizon) 跑 Phase B: IC + IR + FDR + IS/OOS。

    Kill 规则 (方案 §1.1):
      - |IC| < ic_min (默认 0.02) → Kill
      - IS 与 OOS 方向翻转 (sign flip) → Kill
      - OOS p_value FDR 显著为正 且 IS 一致 → PASS

    Args:
        factor_panel: date×symbol 因子值
        returns_panel: date×symbol forward returns (已对齐)
        is_end: IS 截止日 (含), e.g. "2024-12-31"
        oos_end: OOS 截止日 (含)
    """
    ic_series = daily_ic(factor_panel, returns_panel).loc[:oos_end]
    full_stats = ic_summary(ic_series)

    is_mask = ic_series.index <= pd.Timestamp(is_end)
    oos_mask = ic_series.index > pd.Timestamp(is_end)
    is_series = ic_series[is_mask]
    oos_series = ic_series[oos_mask]
    is_stats = ic_summary(is_series)
    oos_stats = ic_summary(oos_series)

    rolling_mean = ic_series.rolling(60, min_periods=30).mean()
    rolling_std = ic_series.rolling(60, min_periods=30).std(ddof=1)
    rolling_ir = (rolling_mean / rolling_std).replace([np.inf, -np.inf], np.nan)
    rolling_clean = rolling_ir.dropna()
    rolling_summary = {
        "window": 60,
        "n": len(rolling_clean),
        "mean": float(rolling_clean.mean())
        if not rolling_clean.empty
        else float("nan"),
        "median": float(rolling_clean.median())
        if not rolling_clean.empty
        else float("nan"),
        "last": float(rolling_clean.iloc[-1])
        if not rolling_clean.empty
        else float("nan"),
    }

    # t-test OOS 显著性 → p_value → BH q_value
    oos_clean = oos_series.dropna().values
    if len(oos_clean) >= 5:
        _, p_val = ttest_1samp(oos_clean, 0.0)
    else:
        t_stat, p_val = float("nan"), float("nan")

    is_sign = np.sign(is_stats.get("mean", 0.0))
    oos_sign = np.sign(oos_stats.get("mean", 0.0))
    aligned = (is_sign == oos_sign) and (is_sign != 0)

    # Kill 规则
    reasons: list[str] = []
    if not np.isfinite(full_stats.get("mean", float("nan"))):
        verdict = "INCONCLUSIVE"
        reasons.append("IC NaN (data insufficient)")
    elif abs(full_stats["mean"]) < ic_min:
        verdict = "KILL"
        reasons.append(f"|mean IC|={abs(full_stats['mean']):.4f} < {ic_min}")
    elif not aligned:
        verdict = "KILL"
        reasons.append(
            f"IS/OOS sign flip: IS sign={is_sign:+.2f}, OOS sign={oos_sign:+.2f}"
        )
    elif not np.isfinite(oos_stats.get("mean", float("nan"))):
        verdict = "BORDERLINE"
        reasons.append("OOS mean IC NaN")
    else:
        verdict = "PENDING_FDR"
        reasons.append("通过 IC 与方向门槛，等待批量 BH-FDR 校正")

    return PhaseBResult(
        factor=factor_name,
        horizon=horizon,
        full=full_stats,
        is_=is_stats,
        oos=oos_stats,
        rolling_ir=rolling_summary,
        pvalue_oos=float(p_val) if np.isfinite(p_val) else float("nan"),
        qvalue_oos=None,
        is_oos_sign_aligned=bool(aligned),
        verdict=verdict,
        kill_reason="; ".join(reasons),
    )


def apply_batch_fdr(results: list[PhaseBResult], alpha: float = 0.05) -> None:
    """对同批 Phase B 候选的 OOS p 值统一做 BH-FDR，并完成 verdict。"""
    qvalues = bh_fdr(np.array([r.pvalue_oos for r in results], dtype=float))
    for result, qvalue in zip(results, qvalues, strict=True):
        result.qvalue_oos = float(qvalue) if np.isfinite(qvalue) else None
        if result.verdict != "PENDING_FDR":
            continue
        if result.qvalue_oos is None or not is_significant_at(
            result.pvalue_oos, result.qvalue_oos, alpha
        ):
            result.verdict = "BORDERLINE"
            q_text = "nan" if result.qvalue_oos is None else f"{result.qvalue_oos:.3g}"
            result.kill_reason = (
                f"IC/方向通过，但 OOS p={result.pvalue_oos:.3g}, "
                f"BH q={q_text} 未达 alpha={alpha}"
            )
        else:
            result.verdict = "PASS"
            result.kill_reason = (
                f"IC={result.full['mean']:+.4f}, IR={result.full['ir']:+.2f}, "
                f"OOS p={result.pvalue_oos:.3g}, BH q={result.qvalue_oos:.3g}"
            )
