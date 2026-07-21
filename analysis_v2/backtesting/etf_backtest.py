"""ETF rotation backtesting engine — Beta+Alpha two-layer strategy.

Implements the v19 final strategy configuration for platform replciation:
  Beta Layer:  vol(50%) + trend-R²(50%) on 20d window, top-3 ETFs, monthly rebalance
  Alpha Layer: VPT(20d) stock selection within sectors mapped from chosen ETFs
  Bridge:      ETF2IND mapping table + HS300 PIT constituents
  Cost:        comm=0.0005, slip=0.001, stamp_duty=0.0005

Usage:
    from analysis_v2.backtesting.etf_backtest import run_beta_alpha
    nav, metrics = run_beta_alpha(etf_close, etf_volume, stock_close, stock_volume,
                                  hb_pit, ind_map)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Strategy constants (from v19 final) ──
BETA_WINDOW = 20
ALPHA_WINDOW = 20
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
CASH_ETF = "511880.SH"

# ── ETF definitions ──
BROAD_ETFS: set[str] = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}
FIXED_INCOME_ETFS: set[str] = {"511010.SH", "511220.SH", "511880.SH"}

ETF2IND: dict[str, str | list[str]] = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}

# ── Helpers ──


def _rolling_trend_r2(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Vectorized rolling R² of price vs. a linear time trend.

    Replaces a per-column, per-row Python double loop (O(cols × n × window))
    with pandas' rolling correlation (O(cols × n) at the pandas/C level).

    Math: for simple OLS y = a + b*x, R² == corr(x, y)**2, and Pearson
    correlation is invariant to affine transforms of either variable — so
    correlating against any globally increasing index (e.g. 0..n-1) gives
    the same per-window R² as re-basing x to [0, window-1] inside each
    window, which is what the original hand-rolled loop did.

    Row alignment: the original loop assigns row i's score from the window
    of days *strictly before* i (``vals[i-window:i]``, excluding day i
    itself). ``DataFrame.rolling(window).corr(x)`` at row i uses the window
    ending *at* i (inclusive); shifting the result by 1 row reproduces the
    original's window exactly.

    Known, bounded behavior difference vs. the original loop: this
    implementation requires a *full* window of non-NaN prices
    (``min_periods=window``), while the original tolerated a partial window
    with as few as 5 valid points (relevant only in the ~`window`-day
    stretch right after an ETF's own inception, before that column has
    `window` days of history — negligible for a multi-year backtest and
    documented here rather than silently reproduced).
    """
    n = len(close)
    x = pd.Series(np.arange(n, dtype=float), index=close.index)
    corr = close.rolling(window, min_periods=window).corr(x)
    return (corr**2).shift(1)


def _compute_beta_score(etf_close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Compute ETF beta score: vol(50%) + trend-R²(50%), ranked cross-sectionally.

    Returns a DataFrame (date × etf_code) with scores in [0, 1].
    """
    log_ret = np.log(etf_close / etf_close.shift(1))
    vol = log_ret.rolling(window).std().fillna(0) * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=False).fillna(0.5)

    trnd_score = _rolling_trend_r2(etf_close, window)
    trnd_rank = trnd_score.fillna(0).rank(axis=1, pct=True).fillna(0.5)

    return vol_rank * 0.5 + trnd_rank * 0.5


def _compute_vpt20(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Compute windowed VPT(20d), ranked cross-sectionally."""
    pct_chg = close.pct_change().fillna(0)
    vpt = (pct_chg * volume).rolling(20).sum() / volume.rolling(20).sum().replace(
        0, np.nan
    )
    return vpt.rank(axis=1, pct=True).fillna(0.5)


def compute_beta_alpha_eligibility(
    etf_close: pd.DataFrame,
    stock_close: pd.DataFrame,
    hb_pit: dict[str, set[str]],
    ind_map: dict[str, list[str]],
    broad_top_n: int = 20,
    alpha_top_n: int = 5,
) -> dict[str, set[str]]:
    """拼 Beta+Alpha 每月合格股票集合（W1.2 行业内条件 IC scan 的 mask 输入）。

    复刻 run_beta_alpha 内部"月末选 top-3 ETF → 经 ETF2IND/ind_map 解析到行业
    → ∩ HS300 PIT 成分"的拼装逻辑（etf_backtest.py L286-345），但**只输出每月
    合格集合**、不算 NAV，常用于 evaluation/conditional_ic.py::build_eligibility_mask
    的输入。算法口径与 run_beta_alpha 一致，但作为独立函数不修改后者，避免影响
    v19 字节级锁定（tests/test_etf_backtest.py::TestRunBetaAlphaDefaultsReproduceV19）。

    Args:
        etf_close: ETF close 面板（date × etf_code），用于 Beta 层选 ETF
        stock_close: 个股 close 面板（date × symbol），用于把候选池限定在
            有行情覆盖的股票上（与 run_beta_alpha 内部 `s in stock_close.columns`
            检查一致；过滤掉 PIT 进入但已退市/无数据的 symbol）
        hb_pit: {date_str(YYYY-MM-DD): set(symbol)}，HS300 PIT 月度快照
        ind_map: {industry_l1: [symbols]}，申万一级 → 成分
        broad_top_n: 与 run_beta_alpha 同名参数一致（默认 20）
        alpha_top_n: 仅用于精确选股数；本函数输出"行业内候选池"，
            不做 top-n 截断（条件 IC 框架按截面算 IC，需保留全候选，而非只留 5 只）

    Returns:
        {date_str: set(symbol)}，每月末合格股票集合
    """
    beta_scores = _compute_beta_score(etf_close)
    dates = etf_close.index.tolist()
    rebal_dates = sorted(
        set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    )

    eligible_by_date: dict[str, set[str]] = {}
    for t in rebal_dates:
        y = t  # 月末当日作为评估日
        v = (
            beta_scores.loc[y].dropna()
            if y in beta_scores.index
            else pd.Series(dtype=float)
        )
        if len(v) == 0:
            continue
        top3 = v.sort_values(ascending=False).head(3).index.tolist()

        y_str = str(y)[:10]
        snap_dates = sorted(d for d in hb_pit if d <= y_str)
        pit_set = hb_pit.get(snap_dates[-1], set()) if snap_dates else set()

        sel: set[str] = set()
        for e in top3:
            if e in BROAD_ETFS:
                # 宽基：整个 PIT 池里在 stock_close 有行情覆盖的部分都是候选
                # （run_beta_alpha L318-323 里用 alpha_scores 排序后截 broad_top_n，
                #  这里保留全 PIT 让条件 IC 框架自己处理 min_stocks/截面 dropna）
                sel |= {s for s in pit_set if s in stock_close.columns}
            elif e in ETF2IND:
                ind_s = ETF2IND[e]
                iss: list[str] = []
                if isinstance(ind_s, list):
                    for i_ind in ind_s:
                        iss.extend(ind_map.get(i_ind, []))
                else:
                    iss = ind_map.get(ind_s, [])
                iss = [s for s in iss if s in pit_set and s in stock_close.columns]
                sel.update(iss)
            elif e in FIXED_INCOME_ETFS:
                continue
        if sel:
            eligible_by_date[y_str] = sel
    return eligible_by_date


def _compute_metrics(
    nav: pd.Series, benchmark: pd.Series | None = None
) -> dict[str, float]:
    """Compute performance metrics from a NAV series."""
    rets = nav.pct_change().dropna()
    ar = (1 + rets.mean()) ** 252 - 1
    av = rets.std() * np.sqrt(252)
    sharpe = ar / av if av > 0 else 0
    dd = (nav.values / np.maximum.accumulate(nav.values) - 1).min()
    calmar = ar / abs(dd) if dd < 0 else 0

    ir = 0.0
    if benchmark is not None:
        br = benchmark.pct_change().dropna()
        common = rets.index.intersection(br.index)
        ex = rets.loc[common] - br.loc[common]
        ir = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else 0

    win_rate = (rets > 0).mean()
    monthly = nav.resample("ME").last().pct_change().dropna()
    max_gain = monthly.max() if len(monthly) > 0 else 0.0
    max_loss = monthly.min() if len(monthly) > 0 else 0.0
    return {
        "annual_return": round(float(ar), 6),
        "sharpe_ratio": round(float(sharpe), 4),
        "max_drawdown": round(float(dd), 6),
        "calmar_ratio": round(float(calmar), 4),
        "information_ratio": round(float(ir), 4),
        "win_rate": round(float(win_rate), 4),
        "total_return": round(float(nav.iloc[-1] / nav.iloc[0] - 1), 6),
        "monthly_max_gain": round(float(max_gain), 6),
        "monthly_max_loss": round(float(max_loss), 6),
    }


# ── Backtest implementations ──


def run_beta_only(
    etf_close: pd.DataFrame, etf_volume: pd.DataFrame | None = None
) -> pd.Series:
    """Pure ETF rotation Beta layer backtest.

    Returns NAV Series (same index as etf_close).
    Cost: comm*2 + slip*2 + stamp_duty on rebalance.

    ``etf_volume`` is accepted for call-site backward compatibility
    (analysis_v2/cli_commands/etf.py passes it) but is currently unused —
    the v19 beta score is vol(50%) + trend-R²(50%) on price alone.
    """
    scores = _compute_beta_score(etf_close)

    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=etf_close.index, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_rebal = COMM * 2 + SLIP * 2 + STAMP_DUTY

    pos: list[tuple[str, float]] = []
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        # Daily P&L
        if pos:
            dr = sum(
                w * (etf_close.loc[t, c] / etf_close.loc[y, c] - 1)
                for c, w in pos
                if pd.notna(etf_close.loc[t, c]) and etf_close.loc[y, c] > 0
            )
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # Rebalance on month-end
        if t not in rebal_dates:
            continue
        v = scores.loc[y].dropna() if y in scores.index else scores.loc[t].dropna()
        if len(v) == 0:
            pos = [(CASH_ETF, 1.0)]
            continue
        best = v.sort_values(ascending=False).head(BETA_TOP_N)
        pos = [(c, 1.0 / len(best)) for c in best.index]
        nav.iloc[i] *= 1 - cost_rebal

    return nav


def run_beta_alpha(
    etf_close: pd.DataFrame,
    etf_volume: pd.DataFrame,
    stock_close: pd.DataFrame,
    stock_volume: pd.DataFrame,
    hb_pit: dict[str, set[str]],
    ind_map: dict[str, list[str]],
    alpha_top_n: int = ALPHA_TOP_N,
    broad_top_n: int = BROAD_TOP_N,
    reversal_filter_pct: float | None = None,
    stock_weight: float = 1.0,
) -> pd.Series:
    """Full Beta+Alpha two-layer backtest.

    Parameters
    ----------
    etf_close : DataFrame (date × etf_code)
    etf_volume : DataFrame (date × etf_code)
    stock_close : DataFrame (date × stock_symbol) — HS300 PIT universe.
        Passing a wider PIT universe (e.g. HS300+ZZ500) here and in
        ``hb_pit``/``ind_map`` widens the selection radius (W3.1) without
        any code change — this parameter list only exposes the top-N knobs
        that were previously hardcoded module constants.
    stock_volume : DataFrame (date × stock_symbol)
    hb_pit : dict {date_str: set[symbol]} — HS300 PIT constituents by date
    ind_map : dict {industry_l1: list[symbol]} — industry→stock mapping
    alpha_top_n : stocks picked per industry-mapped ETF slot (W3.1).
        Default = module ALPHA_TOP_N, reproduces v19 exactly.
    broad_top_n : stocks picked for broad-index ETF slots / fallback pool
        (W3.1). Default = module BROAD_TOP_N, reproduces v19 exactly.
    reversal_filter_pct : if set (e.g. 0.1), drop the top
        ``reversal_filter_pct`` fraction of each candidate pool by trailing
        20d price return *before* ranking by VPT20 (W2.2 short-term
        reversal tail filter). None (default) reproduces v19 exactly —
        the filter is applied to the candidate list feeding the existing
        selection loop, so with this off the loop is byte-for-byte the
        v19 algorithm.
    stock_weight : fraction of each resolved ETF-slot's capital allocated
        to its individual stock picks; the remainder is held directly in
        that slot's own ETF (W3.3 layered holding, e.g. 0.5 = "ETF-anchored
        50% + stock-picked 50%" per slot). 1.0 (default) reproduces v19's
        flat equal-weight-across-all-picks exactly. Does not apply to the
        fallback pool (no single ETF to anchor a diffuse fallback to).

    Returns NAV Series.
    """
    beta_scores = _compute_beta_score(etf_close)
    alpha_scores = _compute_vpt20(stock_close, stock_volume)
    mom20 = stock_close.pct_change(20) if reversal_filter_pct is not None else None

    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=etf_close.index, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_stk = COMM * 2 + SLIP * 2 + STAMP_DUTY
    cost_etf = COMM * 2 + SLIP * 2

    def _drop_reversal_tail(candidates: list[str], as_of: object) -> list[str]:
        """Drop the top reversal_filter_pct fraction by trailing 20d return.

        No-op (returns candidates unchanged) when reversal_filter_pct is
        None or too few candidates have valid momentum to rank reliably.
        """
        if reversal_filter_pct is None or mom20 is None or not candidates:
            return candidates
        if as_of not in mom20.index:
            return candidates
        avail = [s for s in candidates if s in mom20.columns]
        m = mom20.loc[as_of, avail].dropna()
        if len(m) < 5:
            return candidates
        cutoff = m.quantile(1 - reversal_filter_pct)
        excluded = set(m[m >= cutoff].index)
        return [s for s in candidates if s not in excluded]

    pos: list[tuple[str, float]] = []
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        # Daily P&L on existing positions
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in etf_close.columns:
                    p_t, p_y = etf_close.loc[t, it], etf_close.loc[y, it]
                else:
                    if t not in stock_close.index or y not in stock_close.index:
                        continue
                    p_t, p_y = stock_close.loc[t, it], stock_close.loc[y, it]
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dr += w * (p_t / p_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # Rebalance on month-end
        if t not in rebal_dates:
            continue

        v = (
            beta_scores.loc[y].dropna()
            if y in beta_scores.index
            else beta_scores.loc[t].dropna()
        )
        if len(v) == 0:
            pos = [(CASH_ETF, 1.0)]
            continue

        top3 = v.sort_values(ascending=False).head(3).index.tolist()

        # HS300 PIT snapshot for this date
        y_str = str(y)[:10]
        snap_dates = sorted(d for d in hb_pit if d <= y_str)
        pit_set = hb_pit.get(snap_dates[-1], set()) if snap_dates else set()

        as_of = y if y in alpha_scores.index else t

        sel: list[str] = []
        # Per-slot stock picks, keyed by the ETF that resolved to them —
        # only used when stock_weight < 1.0 (W3.3). Captured by slicing
        # `sel` around each slot's block so the selection algorithm itself
        # (including its exact stopping conditions) is untouched.
        slot_stocks: dict[str, list[str]] = {}
        for e in top3:
            before = len(sel)
            if e in BROAD_ETFS:
                at = (
                    alpha_scores.loc[y].dropna().sort_values(ascending=False)
                    if y in alpha_scores.index
                    else alpha_scores.loc[t].dropna().sort_values(ascending=False)
                )
                candidates = _drop_reversal_tail(at.index.tolist(), as_of)
                for s in candidates:
                    if s not in sel and s in stock_close.columns and s in pit_set:
                        sel.append(s)
                        if len(sel) >= broad_top_n:
                            break
            elif e in ETF2IND:
                ind_s = ETF2IND[e]
                iss: list[str] = []
                if isinstance(ind_s, list):
                    for i_ind in ind_s:
                        iss.extend(ind_map.get(i_ind, []))
                else:
                    iss = ind_map.get(ind_s, [])
                iss = [s for s in iss if s in pit_set and s in stock_close.columns]
                iss = _drop_reversal_tail(iss, as_of)
                ia = (
                    alpha_scores.loc[
                        y, [s for s in iss if s in alpha_scores.columns]
                    ].dropna()
                    if y in alpha_scores.index
                    else alpha_scores.loc[
                        t, [s for s in iss if s in alpha_scores.columns]
                    ].dropna()
                )
                top_is = (
                    ia.sort_values(ascending=False).head(alpha_top_n).index.tolist()
                )
                for s in top_is:
                    if s not in sel and s in stock_close.columns:
                        sel.append(s)
            elif e in FIXED_INCOME_ETFS:
                continue
            elif e not in sel:
                sel.append(e)

            picked_this_slot = sel[before:]
            if picked_this_slot and all(
                s in stock_close.columns for s in picked_this_slot
            ):
                slot_stocks[e] = picked_this_slot

        # Fallback: pick top VPT20 stocks from full universe
        if not sel:
            at = (
                alpha_scores.loc[y].dropna().sort_values(ascending=False)
                if y in alpha_scores.index
                else alpha_scores.loc[t].dropna().sort_values(ascending=False)
            )
            candidates = _drop_reversal_tail(at.index.tolist(), as_of)
            sel.extend(
                s
                for s in candidates[:broad_top_n]
                if s in stock_close.columns and s in pit_set
            )
            if not sel:
                pos = [(CASH_ETF, 1.0)]
                continue

        if stock_weight >= 1.0 or not slot_stocks:
            # v19-exact flat equal-weight path.
            sc_cnt = len([s for s in sel if s in stock_close.columns])
            ef_cnt = len([s for s in sel if s in etf_close.columns])
            if sc_cnt > 0:
                pos = [(s, 1.0 / sc_cnt) for s in sel if s in stock_close.columns]
            else:
                pos = [(s, 1.0 / max(ef_cnt, 1)) for s in sel]
            n = max(len(sel), 1)
            avg_cost = (sc_cnt * cost_stk + ef_cnt * cost_etf) / n
        else:
            # Layered holding (W3.3): each resolved slot keeps the flat
            # 1/len(sel) share it would have gotten under the v19 scheme,
            # but that share is split stock_weight -> its own stocks
            # (equal weight within slot) and (1-stock_weight) -> holding
            # the slot's ETF directly. Non-slotted picks (bare pass-through
            # ETFs, e.g. cross-border/commodity) are unaffected.
            n_total = len(sel)
            flat_share = 1.0 / n_total if n_total else 0.0
            weighted: dict[str, float] = {}
            slotted_symbols = {s for picks in slot_stocks.values() for s in picks}
            for s in sel:
                if s not in slotted_symbols:
                    weighted[s] = weighted.get(s, 0.0) + flat_share
            for etf_code, picks in slot_stocks.items():
                slot_share = flat_share * len(picks)
                per_stock = slot_share * stock_weight / len(picks)
                for s in picks:
                    weighted[s] = weighted.get(s, 0.0) + per_stock
                weighted[etf_code] = weighted.get(etf_code, 0.0) + slot_share * (
                    1 - stock_weight
                )
            pos = list(weighted.items())
            sc_cnt_w = sum(w for s, w in pos if s in stock_close.columns)
            ef_cnt_w = sum(w for s, w in pos if s in etf_close.columns)
            avg_cost = sc_cnt_w * cost_stk + ef_cnt_w * cost_etf

        nav.iloc[i] *= 1 - min(avg_cost, 0.02)

    return nav


def run_alpha_only(
    stock_close: pd.DataFrame,
    stock_volume: pd.DataFrame,
    hb_pit: dict[str, set[str]] | None = None,
    broad_top_n: int = BROAD_TOP_N,
    reversal_filter_pct: float | None = None,
) -> pd.Series:
    """Alpha layer only: VPT(20d) stock selection on HS300 universe.

    Parameters
    ----------
    stock_close : DataFrame (date × symbol)
    stock_volume : DataFrame (date × symbol)
    hb_pit : optional dict {date_str: set[symbol]} for PIT filtering
    broad_top_n : stock pick count (W3.1). Default = module BROAD_TOP_N,
        reproduces v19 exactly.
    reversal_filter_pct : if set, drop the top fraction by trailing 20d
        return before ranking by VPT20 (W2.2). None (default) reproduces
        v19 exactly.

    Returns NAV Series.
    """
    alpha_scores = _compute_vpt20(stock_close, stock_volume)
    mom20 = stock_close.pct_change(20) if reversal_filter_pct is not None else None

    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=stock_close.index, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_stk = COMM * 2 + SLIP * 2 + STAMP_DUTY

    pos: list[tuple[str, float]] = []
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        if pos:
            dr = 0.0
            for it, w in pos:
                p_t = stock_close.loc[t, it] if t in stock_close.index else np.nan
                p_y = stock_close.loc[y, it] if y in stock_close.index else np.nan
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dr += w * (p_t / p_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if t not in rebal_dates:
            continue

        as_of = y if y in alpha_scores.index else t
        at = (
            alpha_scores.loc[y].dropna().sort_values(ascending=False)
            if y in alpha_scores.index
            else alpha_scores.loc[t].dropna().sort_values(ascending=False)
        )
        ranked = at.index.tolist()
        if (
            reversal_filter_pct is not None
            and mom20 is not None
            and as_of in mom20.index
        ):
            avail = [s for s in ranked if s in mom20.columns]
            m = mom20.loc[as_of, avail].dropna()
            if len(m) >= 5:
                cutoff = m.quantile(1 - reversal_filter_pct)
                excluded = set(m[m >= cutoff].index)
                ranked = [s for s in ranked if s not in excluded]

        if hb_pit is not None:
            y_str = str(y)[:10]
            snap_dates = sorted(d for d in hb_pit if d <= y_str)
            pit_set = hb_pit.get(snap_dates[-1], set()) if snap_dates else set()
            sel = [s for s in ranked[:broad_top_n] if s in pit_set]
        else:
            sel = ranked[:broad_top_n]

        if not sel:
            pos = [(CASH_ETF, 1.0)]
            continue

        pos = [(s, 1.0 / len(sel)) for s in sel]
        nav.iloc[i] *= 1 - cost_stk

    return nav
