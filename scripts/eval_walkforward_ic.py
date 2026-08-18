"""Walk-forward IC evaluation for industry_reversal and smart_money_20 factors.

Evaluates both factors across hs300/csi500/csi1000 universes with
forward horizons 5d/20d/60d, IS period 2023-2025, OOS period 2026.

Usage:
    cd /Users/fengzhi/Downloads/git2/analysis_v2
    python scripts/eval_walkforward_ic.py

Output:
    docs/research/industry_reversal_ic.md
    docs/research/smart_money_ic.md
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("eval.wf_ic")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STOCK_DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
DOCS_DIR = PROJECT_ROOT / "docs" / "research"

IS_START = "2023-01-01"
IS_END = "2025-12-31"
OOS_START = "2026-01-01"
OOS_END = "2026-07-19"

UNIVERSES = {"hs300": "HS300", "csi500": "ZZ500", "csi1000": "ZZ1000"}
WINDOWS = [5, 20, 60]


# ===========================================================================
# Data loading
# ===========================================================================


def load_stock_daily_panel(
    start: str, end: str, symbols: set[str] | None = None
) -> pd.DataFrame:
    """Load stock_daily parquet partitions into a MultiIndex (date, symbol) DataFrame."""
    parts = sorted(os.listdir(STOCK_DAILY_DIR))
    date_pattern = "date="

    frames: list[pd.DataFrame] = []
    batch: list[pd.DataFrame] = []
    for i, part in enumerate(parts):
        if not part.startswith(date_pattern):
            continue
        date_str = part[len(date_pattern) :]
        if date_str < start or date_str > end:
            continue

        p = os.path.join(STOCK_DAILY_DIR, part)
        try:
            df = pd.read_parquet(p, columns=["symbol", "close", "volume", "amount"])
        except Exception:
            continue
        df["symbol"] = df["symbol"].str.lower()
        if symbols:
            df = df[df["symbol"].isin(symbols)]
        df["date"] = pd.Timestamp(date_str)
        batch.append(df)

        # Flush batch every 20 files to manage memory
        if len(batch) >= 20:
            frames.append(pd.concat(batch, ignore_index=True))
            batch = []

        if (i + 1) % 100 == 0:
            logger.info("  Loaded %d/%d date files...", i + 1, len(parts))

    if batch:
        frames.append(pd.concat(batch, ignore_index=True))

    if not frames:
        raise FileNotFoundError(f"No stock_daily data in range {start}..{end}")

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.drop_duplicates(subset=["date", "symbol"], keep="last")
    return panel.set_index(["date", "symbol"]).sort_index()


def build_close_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Extract close price panel (date x symbol)."""
    return panel["close"].unstack("symbol").sort_index()


def build_amount_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Extract amount panel (date x symbol)."""
    return panel["amount"].unstack("symbol").sort_index()


def build_volume_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Extract volume panel (date x symbol)."""
    return panel["volume"].unstack("symbol").sort_index()


# ===========================================================================
# Factor computation
# ===========================================================================


def compute_smart_money_20(
    close: pd.DataFrame, amount: pd.DataFrame, volume: pd.DataFrame
) -> pd.DataFrame:
    """Compute smart_money_20d factor (date x symbol panel).

    Logic from analysis_v2.factors.smart_money_20._smart_money_q
    with window=20, top_pct=0.2.
    """
    window = 20
    top_pct = 0.2

    ret = close.pct_change()
    amt_safe = amount.clip(lower=1)
    S = ret.abs() / np.log(amt_safe)
    vwap = amount / volume.replace(0, np.nan)

    symbols = close.columns
    results: dict[str, pd.Series] = {}
    n_done = 0

    for sym in symbols:
        s_s = S[sym].dropna()
        s_vwap = vwap[sym].dropna()
        s_vol = volume[sym].dropna()

        idx = s_s.index.intersection(s_vwap.index).intersection(s_vol.index)
        if len(idx) < window + 1:
            continue

        s_s = s_s.loc[idx]
        s_vwap = s_vwap.loc[idx]
        s_vol = s_vol.loc[idx]

        q_vals = np.full(len(idx), np.nan)
        for t in range(window, len(idx)):
            sl = slice(t - window, t)
            S_w = s_s.iloc[sl].values
            vol_w = s_vol.iloc[sl].values
            vwap_w = s_vwap.iloc[sl].values

            order = np.argsort(S_w)[::-1]
            sorted_vol = vol_w[order]
            sorted_vwap = vwap_w[order]

            cum_vol = np.cumsum(sorted_vol)
            total_vol = cum_vol[-1]
            if total_vol <= 0 or np.isnan(total_vol):
                continue

            threshold = total_vol * top_pct
            smart_idx = int(np.searchsorted(cum_vol, threshold, side="right") + 1)
            smart_idx = min(smart_idx, len(sorted_vol))

            smart_v = sorted_vol[:smart_idx]
            smart_a = sorted_vwap[:smart_idx] * smart_v
            smart_vwap = smart_a.sum() / smart_v.sum() if smart_v.sum() > 0 else np.nan

            all_a = (vwap_w * vol_w).sum()
            all_v = vol_w.sum()
            all_vwap = all_a / all_v if all_v > 0 else np.nan

            if all_vwap > 0 and np.isfinite(all_vwap) and np.isfinite(smart_vwap):
                q_vals[t] = smart_vwap / all_vwap

        q_series = pd.Series(q_vals, index=idx, name=sym)
        results[sym] = q_series
        n_done += 1

    logger.info("  Smart money computed for %d symbols", n_done)
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_index()


@lru_cache(maxsize=16)
def _load_industry_map(symbols: tuple[str, ...]) -> dict[str, str]:
    """Load industry classification from local parquet files.

    Uses cached industry data for hs300/zz500, falls back to data source
    for other symbols. Returns mapping from symbol -> industry_l1 name.
    """
    symbol_ind: dict[str, str] = {}
    project_root = Path(__file__).resolve().parent.parent

    # Try cached parquet files first (fast path)
    cache_files = [
        project_root / "data_cache" / "temp" / "hs300_industry.parquet",
        project_root / "data_cache" / "temp" / "zz500_industry.parquet",
        # Meta file — comprehensive coverage across all universes
        project_root
        / "data_cache"
        / "market_data"
        / "meta"
        / "industry"
        / "fetch_date=2026-07-04"
        / "data.parquet",
    ]
    for cf in cache_files:
        if cf.exists():
            try:
                col = "industry_l1" if "meta" in str(cf) else "industry"
                df = pd.read_parquet(cf, columns=["symbol", col])
                if col == "industry_l1":
                    df = df.rename(columns={"industry_l1": "industry"})
                    df["symbol"] = df["symbol"].str.lower()
                for _, row in df.iterrows():
                    sym = str(row["symbol"]).lower()
                    ind = str(row["industry"])
                    if sym not in symbol_ind and ind and ind != "nan":
                        symbol_ind[sym] = ind
            except Exception:
                pass

    # Fill remaining symbols from data source
    missing = [s for s in symbols if s not in symbol_ind]
    if missing:
        try:
            from analysis_v2.factors.industry import _industry_symbol_raw_map

            raw_map = _industry_symbol_raw_map(tuple(sorted(missing)))
            for sym, ind in raw_map:
                if ind and ind != "Unknown":
                    symbol_ind[sym] = ind
        except Exception:
            pass

    return symbol_ind


def compute_industry_reversal(close: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    """Compute industry_reversal factor (date x symbol panel).

    Proxied via equal-weighted industry returns within the universe.
    """
    symbols = list(close.columns)
    symbol_ind = _load_industry_map(tuple(sorted(symbols)))
    if not symbol_ind:
        logger.warning("No industry classification found")
        return pd.DataFrame()

    valid_syms = [s for s in close.columns if s in symbol_ind]
    if not valid_syms:
        return pd.DataFrame()

    close_sub = close[valid_syms].copy()
    ind_series = pd.Series({s: symbol_ind.get(s, "UNKNOWN") for s in valid_syms})

    # Daily industry returns (equal-weighted)
    ret_daily = close_sub.pct_change()
    ind_ret = ret_daily.groupby(ind_series, axis=1).mean()

    # Rolling cumulative return
    ind_cum = ind_ret.rolling(horizon, min_periods=max(3, horizon // 2)).apply(
        lambda x: (1 + x).prod() - 1, raw=False
    )

    # Reversal = -industry return
    factor_panel = pd.DataFrame(index=close_sub.index, columns=close_sub.columns)
    for sym in valid_syms:
        ind = symbol_ind[sym]
        if ind in ind_cum.columns:
            factor_panel[sym] = -ind_cum[ind]

    return factor_panel.dropna(how="all")


# ===========================================================================
# Forward returns
# ===========================================================================


def compute_forward_returns(
    close: pd.DataFrame, windows: list[int]
) -> dict[int, pd.DataFrame]:
    """Compute forward returns for each horizon."""
    returns: dict[int, pd.DataFrame] = {}
    close_idx = pd.DatetimeIndex(close.index)
    for w in windows:
        fwd = close.shift(-w)
        ret = fwd.values / close.values - 1
        ret = pd.DataFrame(ret, index=close_idx, columns=close.columns)
        ret = ret.iloc[:-w]
        returns[w] = ret.replace([np.inf, -np.inf], np.nan)
    return returns


# ===========================================================================
# IC computation
# ===========================================================================


@dataclass
class PeriodICResult:
    ic_mean: float
    ic_ir: float
    ic_std: float
    win_rate: float
    n_dates: int
    ic_series: list[float] = field(default_factory=list, repr=False)

    @classmethod
    def from_ic_series(cls, ic: pd.Series) -> PeriodICResult:
        ic_clean = ic.dropna()
        if len(ic_clean) == 0:
            return cls(
                ic_mean=float("nan"),
                ic_ir=float("nan"),
                ic_std=float("nan"),
                win_rate=float("nan"),
                n_dates=0,
            )
        m = float(ic_clean.mean())
        s = float(ic_clean.std())
        ir = m / s if s > 0 else 0.0
        wr = float((ic_clean > 0).mean())
        return cls(
            ic_mean=m,
            ic_ir=ir,
            ic_std=s,
            win_rate=wr,
            n_dates=len(ic_clean),
            ic_series=ic_clean.to_list(),
        )


def compute_rank_ic(
    factor_panel: pd.DataFrame, fwd_returns: pd.DataFrame, min_stocks: int = 10
) -> pd.Series:
    """Compute daily rank IC (Spearman correlation) between factor and forward returns."""
    common_dates = factor_panel.index.intersection(fwd_returns.index)
    common_syms = factor_panel.columns.intersection(fwd_returns.columns)

    if len(common_dates) == 0 or len(common_syms) == 0:
        return pd.Series(dtype=float)

    f = factor_panel.loc[common_dates, common_syms]
    r = fwd_returns.loc[common_dates, common_syms]

    ic_values: dict[pd.Timestamp, float] = {}
    for date in common_dates:
        f_row = f.loc[date].dropna()
        r_row = r.loc[date].dropna()
        common = f_row.index.intersection(r_row.index)
        if len(common) < min_stocks:
            continue
        ic_values[date] = f_row[common].rank().corr(r_row[common].rank())

    return pd.Series(ic_values).sort_index()


# ===========================================================================
# Walk-forward result
# ===========================================================================


@dataclass
class WalkForwardResult:
    factor_name: str
    universe: str
    window: int
    n_stocks_avg: float
    is_period: str
    oos_period: str

    is_ic: PeriodICResult
    oos_ic: PeriodICResult

    wf_train_ic: list[float] = field(default_factory=list)
    wf_test_ic: list[float] = field(default_factory=list)
    wf_n_splits: int = 0

    ic_drop: float = 0.0
    oos_stable: bool = False

    def __post_init__(self):
        if self.is_ic.ic_mean != 0 and not np.isnan(self.is_ic.ic_mean):
            self.ic_drop = (self.is_ic.ic_mean - self.oos_ic.ic_mean) / abs(
                self.is_ic.ic_mean
            )
        self.oos_stable = (
            not np.isnan(self.oos_ic.ic_mean)
            and abs(self.oos_ic.ic_mean) > 0.02
            and np.sign(self.oos_ic.ic_mean) == np.sign(self.is_ic.ic_mean)
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("is_ic", None)
        d.pop("oos_ic", None)
        d["is_ic_mean"] = self.is_ic.ic_mean
        d["is_ic_ir"] = self.is_ic.ic_ir
        d["is_ic_std"] = self.is_ic.ic_std
        d["is_win_rate"] = self.is_ic.win_rate
        d["is_n_dates"] = self.is_ic.n_dates
        d["oos_ic_mean"] = self.oos_ic.ic_mean
        d["oos_ic_ir"] = self.oos_ic.ic_ir
        d["oos_ic_std"] = self.oos_ic.ic_std
        d["oos_win_rate"] = self.oos_ic.win_rate
        d["oos_n_dates"] = self.oos_ic.n_dates
        return d


# ===========================================================================
# Main evaluation
# ===========================================================================


def evaluate_factor(
    factor_name: str,
    compute_fn,
    close_panel: pd.DataFrame,
    amount_panel: pd.DataFrame | None,
    volume_panel: pd.DataFrame | None,
    universe_name: str,
) -> list[WalkForwardResult]:
    """Evaluate one factor across all windows for one universe."""
    results: list[WalkForwardResult] = []
    fwd_returns = compute_forward_returns(close_panel, WINDOWS)

    for window in WINDOWS:
        logger.info("  [%s] %s window=%dd", universe_name, factor_name, window)

        try:
            if amount_panel is not None and volume_panel is not None:
                factor_panel = compute_fn(close_panel, amount_panel, volume_panel)
            else:
                factor_panel = compute_fn(close_panel, window)
        except Exception as e:
            logger.warning("  Factor computation failed: %s", e)
            continue

        if factor_panel.empty:
            logger.warning(
                "  Factor panel empty for %s window=%dd", factor_name, window
            )
            continue

        fwd = fwd_returns.get(window)
        if fwd is None:
            continue

        # IS IC
        is_factor = factor_panel.loc[IS_START:IS_END].copy()
        is_factor = is_factor.dropna(how="all").dropna(axis=1, how="all")
        is_fwd = fwd.loc[IS_START:IS_END].copy()
        is_fwd = is_fwd.dropna(how="all").dropna(axis=1, how="all")
        ic_is = compute_rank_ic(is_factor, is_fwd)
        is_result = PeriodICResult.from_ic_series(ic_is)

        # OOS IC
        oos_factor = factor_panel.loc[OOS_START:OOS_END].copy()
        oos_factor = oos_factor.dropna(how="all").dropna(axis=1, how="all")
        oos_fwd = fwd.loc[OOS_START:OOS_END].copy()
        oos_fwd = oos_fwd.dropna(how="all").dropna(axis=1, how="all")
        ic_oos = compute_rank_ic(oos_factor, oos_fwd)
        oos_result = PeriodICResult.from_ic_series(ic_oos)

        # Walk-forward within IS
        wf_train_ics: list[float] = []
        wf_test_ics: list[float] = []
        n_splits = 0
        train_len = 126
        test_len = 63
        dates = ic_is.dropna().index.sort_values()
        if len(dates) >= train_len + test_len:
            for start_idx in range(0, len(dates) - train_len - test_len, test_len):
                tr_dates = dates[start_idx : start_idx + train_len]
                te_dates = dates[
                    start_idx + train_len : start_idx + train_len + test_len
                ]
                wf_train_ics.append(float(ic_is.loc[tr_dates].mean()))
                wf_test_ics.append(float(ic_is.loc[te_dates].mean()))
                n_splits += 1

        n_avg = float(factor_panel.notna().sum(axis=1).mean())

        r = WalkForwardResult(
            factor_name=f"{factor_name}_{window}d",
            universe=universe_name,
            window=window,
            n_stocks_avg=n_avg,
            is_period=f"{IS_START} to {IS_END}",
            oos_period=f"{OOS_START} to {OOS_END}",
            is_ic=is_result,
            oos_ic=oos_result,
            wf_train_ic=wf_train_ics,
            wf_test_ic=wf_test_ics,
            wf_n_splits=n_splits,
        )
        results.append(r)

    return results


# ===========================================================================
# Report generation
# ===========================================================================


def generate_markdown_report(
    results: list[WalkForwardResult],
    factor_label: str,
    factor_description: str,
    output_path: Path,
) -> None:
    """Generate a markdown IC evaluation report."""
    L: list[str] = []

    L.append(f"# {factor_label} -- Walk-Forward IC 评估报告")
    L.append("")
    L.append(f"> 生成日期: {pd.Timestamp.now().strftime('%Y-%m-%d')}")
    L.append("> 评估框架: analysis_v2 IC evaluation pipeline")
    L.append("")
    L.append("## 因子概述")
    L.append("")
    L.append(factor_description)
    L.append("")
    L.append("## 评估方法")
    L.append("")
    L.append("- **IC 类型**: 日频截面 Rank IC (Spearman)")
    L.append(f"- **IS 区间**: {IS_START} ~ {IS_END}")
    L.append(f"- **OOS 区间**: {OOS_START} ~ {OOS_END}")
    L.append("- **样本池**: hs300 / csi500 / csi1000")
    L.append("- **前瞻窗口**: 5d / 20d / 60d")
    L.append("- **Walk-Forward**: IS 内 6 个月训练 / 3 个月测试滚动窗口")
    L.append("")

    # Summary table
    L.append("## 汇总表")
    L.append("")
    L.append(
        "| 因子 | 样本池 | 窗口 | IS IC | IS IR | OOS IC | OOS IR | IC 衰减 | 稳定性 |"
    )
    L.append(
        "|------|--------|------|-------|-------|--------|--------|---------|--------|"
    )

    for r in sorted(results, key=lambda x: (x.universe, x.window)):
        decay_str = f"{r.ic_drop:.2%}"
        if r.oos_stable:
            stable_str = "OK"
        elif abs(r.oos_ic.ic_mean) > 0.015:
            stable_str = "WEAK"
        else:
            stable_str = "BAD"
        L.append(
            f"| {r.factor_name} | {r.universe} | {r.window}d | "
            f"{r.is_ic.ic_mean:+.4f} | {r.is_ic.ic_ir:+.2f} | "
            f"{r.oos_ic.ic_mean:+.4f} | {r.oos_ic.ic_ir:+.2f} | "
            f"{decay_str} | {stable_str} |"
        )

    L.append("")
    L.append(
        "> IS IC = IS 期间日均 Rank IC 均值; 衰减 = (IS - OOS) / |IS|; OK=OOS IC>0.02且方向一致"
    )

    # Detailed
    L.append("")
    L.append("## 详细结果")
    L.append("")

    for r in sorted(results, key=lambda x: (x.universe, x.window)):
        L.append(f"### {r.factor_name} -- {r.universe}")
        L.append("")
        L.append(f"- **平均样本数**: {r.n_stocks_avg:.0f}")
        L.append("")
        L.append("**IS 期间**:")
        L.append(f"  - IC Mean: {r.is_ic.ic_mean:+.4f}")
        L.append(f"  - IC IR: {r.is_ic.ic_ir:+.2f}")
        L.append(f"  - IC Std: {r.is_ic.ic_std:.4f}")
        L.append(f"  - Win Rate: {r.is_ic.win_rate:.1%}")
        L.append(f"  - 有效天数: {r.is_ic.n_dates}")
        L.append("")
        L.append("**OOS 期间**:")
        L.append(f"  - IC Mean: {r.oos_ic.ic_mean:+.4f}")
        L.append(f"  - IC IR: {r.oos_ic.ic_ir:+.2f}")
        L.append(f"  - IC Std: {r.oos_ic.ic_std:.4f}")
        L.append(f"  - Win Rate: {r.oos_ic.win_rate:.1%}")
        L.append(f"  - 有效天数: {r.oos_ic.n_dates}")
        L.append("")

        if r.wf_n_splits > 0:
            L.append("**Walk-Forward (IS 内滚动)**:")
            L.append(f"  - 拆分次数: {r.wf_n_splits}")
            L.append(f"  - 训练 IC 均值: {np.mean(r.wf_train_ic):+.4f}")
            L.append(f"  - 测试 IC 均值: {np.mean(r.wf_test_ic):+.4f}")
            L.append(f"  - 测试 IC Std: {np.std(r.wf_test_ic):.4f}")
            L.append("")

    # Recommendations
    L.append("## 发布建议")
    L.append("")

    oos_good = [r for r in results if r.oos_stable]
    oos_moderate = [
        r for r in results if not r.oos_stable and abs(r.oos_ic.ic_mean) > 0.015
    ]
    oos_bad = [r for r in results if abs(r.oos_ic.ic_mean) <= 0.015]

    if oos_good:
        L.append("### 建议发布")
        L.append("")
        for r in oos_good:
            L.append(
                f"- **{r.factor_name}** ({r.universe}, {r.window}d): "
                f"OOS IC={r.oos_ic.ic_mean:+.4f}, IR={r.oos_ic.ic_ir:+.2f}. "
                f"建议挂到 P* 策略下做卫星因子。"
            )
        L.append("")

    if oos_moderate:
        L.append("### 条件发布")
        L.append("")
        for r in oos_moderate:
            L.append(
                f"- **{r.factor_name}** ({r.universe}, {r.window}d): "
                f"OOS IC={r.oos_ic.ic_mean:+.4f} 方向正确但较弱，"
                f"建议进一步观察或降低权重使用。"
            )
        L.append("")

    if oos_bad:
        L.append("### 不建议发布")
        L.append("")
        for r in oos_bad:
            reason = (
                "IC 接近零"
                if abs(r.oos_ic.ic_mean) < 0.015
                else f"OOS IC={r.oos_ic.ic_mean:+.4f}"
            )
            L.append(f"- **{r.factor_name}** ({r.universe}, {r.window}d): {reason}。")
        L.append("")

    # Overall
    L.append("## 综合建议")
    L.append("")

    if results:
        best = max(results, key=lambda r: r.oos_ic.ic_mean)
        L.append(
            f"- 最佳组合: **{best.factor_name}** ({best.universe}, {best.window}d), OOS IC={best.oos_ic.ic_mean:+.4f}"
        )

    oos_by_factor: dict[str, list[WalkForwardResult]] = {}
    for r in results:
        base = r.factor_name.rsplit("_", 1)[0]
        oos_by_factor.setdefault(base, []).append(r)

    for fname, fresults in oos_by_factor.items():
        avg_oos = np.mean([fr.oos_ic.ic_mean for fr in fresults])
        avg_oos_s = np.std([fr.oos_ic.ic_mean for fr in fresults])
        L.append(
            f"- **{fname}**: 跨池/跨窗口平均 OOS IC = {avg_oos:+.4f} +/- {avg_oos_s:.4f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(L), encoding="utf-8")
    logger.info("Report written to %s", output_path)


# ===========================================================================
# CLI entry
# ===========================================================================


def main() -> int:
    logger.info("=== Walk-forward IC Evaluation ===")
    logger.info("Data source: %s", STOCK_DAILY_DIR)

    # ------------------------------------------------------------------
    # Load stock universe symbols
    # ------------------------------------------------------------------
    try:
        from analysis_v2.core.symbols import get_stock_pool
    except ImportError:
        logger.error("Cannot import analysis_v2.core.symbols")
        return 1

    universe_symbols: dict[str, list[str]] = {}
    for name, code in UNIVERSES.items():
        syms = get_stock_pool(code)
        universe_symbols[name] = [s.lower() for s in syms]
        logger.info("Universe %s (%s): %d stocks", name, code, len(syms))

    # ------------------------------------------------------------------
    # Load market data (union of all universes)
    # ------------------------------------------------------------------
    all_symbols: set[str] = set()
    for syms in universe_symbols.values():
        all_symbols.update(syms)

    t0 = time.time()
    logger.info("Loading market data (2023-01 ~ 2026-07)...")
    panel = load_stock_daily_panel(start=IS_START, end=OOS_END, symbols=all_symbols)
    logger.info("Loaded %d records in %.1fs", len(panel), time.time() - t0)

    close_panel = build_close_panel(panel)
    amount_panel = build_amount_panel(panel)
    volume_panel = build_volume_panel(panel)
    logger.info("Close panel: %d dates x %d symbols", *close_panel.shape)
    del panel  # free memory

    # ------------------------------------------------------------------
    # Evaluate both factors per universe
    # ------------------------------------------------------------------
    all_results_sm: list[WalkForwardResult] = []
    all_results_ir: list[WalkForwardResult] = []

    for univ_name, syms in universe_symbols.items():
        logger.info("--- Universe: %s ---", univ_name)

        univ_syms = [s for s in syms if s in close_panel.columns]
        if len(univ_syms) < 20:
            logger.warning(
                "Too few symbols in %s: %d, skipping", univ_name, len(univ_syms)
            )
            continue

        c = close_panel[univ_syms]
        a = amount_panel[univ_syms]
        v = volume_panel[univ_syms]

        # ---- Smart Money 20d ----
        logger.info("Evaluating smart_money_20d for %s", univ_name)
        try:
            sm_results = evaluate_factor(
                "smart_money_20d", compute_smart_money_20, c, a, v, univ_name
            )
            all_results_sm.extend(sm_results)
        except Exception as e:
            logger.error("smart_money_20d %s failed: %s", univ_name, e, exc_info=True)

        # ---- Industry Reversal ----
        logger.info("Evaluating industry_reversal for %s", univ_name)
        try:
            ir_results = evaluate_factor(
                "industry_reversal", compute_industry_reversal, c, None, None, univ_name
            )
            all_results_ir.extend(ir_results)
        except Exception as e:
            logger.error("industry_reversal %s failed: %s", univ_name, e, exc_info=True)

    # ------------------------------------------------------------------
    # Generate reports
    # ------------------------------------------------------------------
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    sm_desc = """### 聪明钱因子 (smart_money_20d)

基于天风证券《聪明钱因子 2.0 -- 基于高频数据的机构订单流识别》(2019) 日频近似版。

核心逻辑：
1. 计算聪明度 S = |日收益率| / ln(日成交额)
2. 滚动 20 日窗口，按 S 降序取 top 20% 成交量对应的交易日
3. Q = 聪明钱 VWAP / 全部 VWAP
4. Q > 1 表示聪明钱推高价格（买入信号），Q < 1 表示压低价格

符号约定：因子值越大越好，正向选股。"""

    generate_markdown_report(
        all_results_sm,
        "聪明钱因子 (smart_money_20d)",
        sm_desc,
        DOCS_DIR / "smart_money_ic.md",
    )

    ir_desc = """### 行业反转因子 (industry_reversal)

基于申万一级行业超额收益的反转效应因子。

核心逻辑：
1. 获取个股申万一级行业分类
2. 计算行业过去 N 日累计收益（等权聚合）
3. 因子值 = -行业收益（跌幅越大的行业，反转得分越高）

注：本评估使用等权行业收益替代行业指数，为行业反转 IC 的保守估计。
经典文献指出 A 股行业反转在 20-60d 区间最强。"""

    generate_markdown_report(
        all_results_ir,
        "行业反转因子 (industry_reversal)",
        ir_desc,
        DOCS_DIR / "industry_reversal_ic.md",
    )

    # ------------------------------------------------------------------
    logger.info("=== Evaluation Complete ===")
    logger.info("Smart Money 20d: %d result combinations", len(all_results_sm))
    logger.info("Industry Reversal: %d result combinations", len(all_results_ir))

    if all_results_sm:
        logger.info("Smart Money stats:")
        for r in sorted(all_results_sm, key=lambda x: (x.universe, x.window)):
            logger.info(
                "  %s %s %dd: IS=%.4f OOS=%.4f stable=%s",
                r.factor_name,
                r.universe,
                r.window,
                r.is_ic.ic_mean,
                r.oos_ic.ic_mean,
                r.oos_stable,
            )

    if all_results_ir:
        logger.info("Industry Reversal stats:")
        for r in sorted(all_results_ir, key=lambda x: (x.universe, x.window)):
            logger.info(
                "  %s %s %dd: IS=%.4f OOS=%.4f stable=%s",
                r.factor_name,
                r.universe,
                r.window,
                r.is_ic.ic_mean,
                r.oos_ic.ic_mean,
                r.oos_stable,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
