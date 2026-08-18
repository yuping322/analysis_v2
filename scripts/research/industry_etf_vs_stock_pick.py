"""
Research: Industry ETF rotation vs industry stock picking (Strategy A vs B vs C).

- Strategy A: Pure industry ETF rotation — rank ETFs by 25d momentum, hold top-2 ETFs,
              monthly rebalance, equal weight.
- Strategy B: Industry-level best stock selection — for each chosen industry, rank the
              industry's constituent stocks by 25d momentum, hold top-5 stocks,
              monthly rebalance, equal weight.
- Strategy C: Composite — first pick top-2 industries via ETF momentum, then within
              those industries pick top-5 stocks via stock momentum.

Strategy B is run separately per industry (i.e., we already pre-select the industry,
then pick its top-5 stocks).  Strategy A and C are cross-industry rotations across
all 6 ETFs.

Period:   2020-01-01 to 2026-06-30
Output:   data_cache/temp/reports/industry_etf_vs_stock/report.md
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.core.config import MARKET_DATA_DIR, TEMP_REPORTS_DIR

START = "2020-01-01"
END = "2026-06-30"
MOM_WINDOW = 25
REBAL_MONTHS = 1  # monthly
TOP_ETF = 2
TOP_STOCKS = 5

# ---------------------------------------------------------------------------
# The 6 industries from P3 that have ETF data
# ---------------------------------------------------------------------------
INDUSTRIES: dict[str, str] = {
    "信息": "512480.SH",
    "白酒": "512690.SH",
    "新能源车": "515700.SH",
    "银行": "512800.SH",
    "医药": "512170.SH",
    "消费": "159928.SZ",
}

# Mapping from ETF to SW L1 industry source for stock universe
ETF_INDUSTRY_MAP: dict[str, str] = {
    "512480.SH": "电子",  # 信息 → 电子 (半导体为主)
    "512690.SH": "食品饮料",  # 白酒 → 食品饮料
    "515700.SH": "|汽车|电力设备|",  # 新能源车 → 汽车 + 电力设备 (电池)
    "512800.SH": "银行",
    "512170.SH": "医药生物",
    "159928.SZ": "食品饮料",  # 消费 → 食品饮料 (大消费)
}

BENCH = "000300.SH"  # HS300

# ---------------------------------------------------------------------------
# IO paths
# ---------------------------------------------------------------------------
STOCK_DIR = MARKET_DATA_DIR / "daily" / "stock_daily"
ETF_DIR = MARKET_DATA_DIR / "daily" / "etf_hist"
INDEX_DIR = MARKET_DATA_DIR / "daily" / "index_daily"
META_INDUSTRY = (
    MARKET_DATA_DIR / "meta" / "industry" / "fetch_date=2026-07-04" / "data.parquet"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_partitioned_panel(
    dir_: Path,
    symbol_col: str,
    start: str,
    end: str,
    symbols: list[str] | None = None,
    price_col: str = "close",
) -> pd.DataFrame:
    """Read Hive-partitioned parquet → DataFrame(date × symbol)."""
    parts = []
    s_, e_ = start[:10], end[:10]
    for sub in sorted(dir_.glob("date=*")):
        ds = sub.name.split("=")[1]
        if ds < s_ or ds > e_:
            continue
        pq = sub / "data.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        df["date"] = ds
        if symbols is not None and symbol_col in df.columns:
            df = df[df[symbol_col].isin(symbols)]
        if len(df):
            parts.append(df[["date", symbol_col, price_col]])
    if not parts:
        return pd.DataFrame()
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.drop_duplicates(subset=["date", symbol_col])
    panel = raw.pivot_table(
        index="date", columns=symbol_col, values=price_col, aggfunc="last"
    )
    panel.index = pd.to_datetime(panel.index)
    return panel.sort_index()


def _mom_score_np(y: np.ndarray, x: np.ndarray) -> float:
    """Momentum score from numpy arrays (pre-validated, same length)."""
    if np.std(y) < 1e-10:
        return np.nan
    sl, ic = np.polyfit(x, y, 1)
    if abs(ic) < 1e-12:
        return np.nan
    y_pred = sl * x + ic
    ss_res = ((y - y_pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float((sl / ic * 252) * r2)


def rolling_mom_panel(panel: pd.DataFrame, window: int = MOM_WINDOW) -> pd.DataFrame:
    """Vectorized-ish: rolling polyfit via per-column pd.Series.rolling().apply()."""
    x = np.arange(window)

    def _rolling_mom(series: pd.Series) -> float:
        y = series.dropna().values
        if len(y) < int(window * 0.6):
            return np.nan
        y = y[-window:]
        return _mom_score_np(y, x[: len(y)])

    return panel.aggregate(
        lambda col: col.rolling(window, min_periods=int(window * 0.6)).apply(
            _rolling_mom, raw=False
        )
    )


def monthly_rebal_dates(
    trading_days: pd.DatetimeIndex, start: str, end: str
) -> list[pd.Timestamp]:
    """Pick last trading day of each month between start and end."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    days = trading_days[(trading_days >= s) & (trading_days <= e)]
    if len(days) == 0:
        return []
    df = pd.DataFrame({"day": days})
    df["ym"] = df["day"].dt.to_period("M")
    last_of_month = df.groupby("ym")["day"].max()
    return sorted(last_of_month.tolist())


def backtest_equal_weight(
    prices: pd.DataFrame,  # date × symbol price panel (close)
    rebal_dates: list[pd.Timestamp],
    picks_per_date: dict[pd.Timestamp, list[str]],
) -> tuple[pd.Series, float]:
    """Equal-weight backtest.  prices columns are tradable symbols.
    picks_per_date: rebal_date → list of symbols held until next rebal.
    Returns daily returns series and avg monthly turnover (one-way).
    """
    px = prices.sort_index()
    # Daily return: pct_change computed onETO next row. We want the strategy
    # to hold from rebal-day close to next-rebal-day close. Daily return at
    # day t = (close[t+1]/close[t] - 1) if held at day t.
    rets = px.pct_change().shift(-1)
    # Build daily holdings. Init to NaN, then forward-fill within each hold
    # window (so we keep invested even when prices are NaN on holidays).
    col_arr = px.columns.tolist()
    holdings_arr = np.full(px.shape, np.nan, dtype=float)
    sorted_rebals = sorted(rebal_dates)
    for i, rd in enumerate(sorted_rebals):
        end_rd = sorted_rebals[i + 1] if i + 1 < len(sorted_rebals) else px.index[-1]
        if end_rd > rd:
            mask = (px.index >= rd) & (px.index < end_rd)
        else:
            mask = px.index >= rd
        idx_rows = np.where(mask)[0]
        if len(idx_rows) == 0:
            continue
        picks = picks_per_date.get(rd, [])
        valid_picks = [s for s in picks if s in col_arr]
        if not valid_picks:
            continue
        weight = 1.0 / len(valid_picks)
        col_idx = [col_arr.index(c) for c in valid_picks]
        holdings_arr[idx_rows[:, None], col_idx] = weight
    # Daily strategy return = Σ (weight * next-day return). Days with no
    # holdings at all are NaN (will be skipped in metrics).
    strat_ret = pd.Series(np.nansum(holdings_arr * rets.values, axis=1), index=px.index)
    # Drop days where holdings were all-zero (no position) → NaN
    has_pos = np.nansum(np.isfinite(holdings_arr), axis=1) > 0
    strat_ret = strat_ret[has_pos].dropna()
    # Turnover: at each rebal, sum |new_weights - old_weights| / 2 (one-way)
    turns = []
    prev_weights = pd.Series(0.0, index=px.columns)
    for rd in sorted_rebals:
        picks = picks_per_date.get(rd, [])
        valid_picks = [s for s in picks if s in px.columns]
        new_weights = pd.Series(0.0, index=px.columns)
        if valid_picks:
            new_weights.loc[valid_picks] = 1.0 / len(valid_picks)
        turnover = (new_weights - prev_weights).abs().sum() / 2
        turns.append(turnover)
        prev_weights = new_weights
    avg_turnover = float(np.mean(turns)) if turns else 0.0
    return strat_ret, avg_turnover


def perf_metrics(returns: pd.Series, bench: pd.Series, freq: int = 252) -> dict:
    """Compute annualized return, Sharpe, maxDD, IR vs benchmark."""
    if returns.empty:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "ir_vs_bench": 0.0,
            "n_days": 0,
        }
    cum = (1 + returns).cumprod()
    ann_ret = (
        float(cum.iloc[-1] ** (freq / len(returns)) - 1) if len(returns) > 0 else 0.0
    )
    sharpe = (
        float(returns.mean() / returns.std() * np.sqrt(freq))
        if returns.std() > 0
        else 0.0
    )
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = float(dd.min())
    # IR vs benchmark
    common = pd.concat([returns, bench], axis=1, join="inner").dropna()
    ir = 0.0
    if len(common) > 30:
        active = common.iloc[:, 0] - common.iloc[:, 1]
        ir = (
            float(active.mean() / active.std() * np.sqrt(freq))
            if active.std() > 0
            else 0.0
        )
    return {
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "ir_vs_bench": ir,
        "n_days": len(returns),
    }


def get_constituents(industry_name: str, industry_df: pd.DataFrame) -> list[str]:
    """Resolve SW L1 industry (or pipe-delimited union) → uppercase symbols."""
    if industry_name.startswith("|"):
        names = [s for s in industry_name.split("|") if s]
        combined: list[str] = []
        for n in names:
            m = industry_df[industry_df["industry_l1"] == n]
            combined.extend([s.upper() for s in m["symbol"].unique().tolist()])
        return sorted(set(combined))
    m = industry_df[industry_df["industry_l1"] == industry_name]
    return sorted({s.upper() for s in m["symbol"].unique().tolist()})


# ---------------------------------------------------------------------------
# Strategy engines
# ---------------------------------------------------------------------------
def strategy_a_picks(
    etf_mom: pd.DataFrame,  # date × ETF momentum, only the 6 ETFs columns
    rebal_dates: list[pd.Timestamp],
) -> dict[pd.Timestamp, list[str]]:
    """Top-2 ETFs by 25d momentum at each rebal date. Equal weight."""
    picks = {}
    for rd in rebal_dates:
        if rd not in etf_mom.index:
            # snap to nearest prior date with valid mom
            prior = etf_mom.index[etf_mom.index <= rd]
            if len(prior) == 0:
                continue
            rd_use = prior[-1]
        else:
            rd_use = rd
        row = etf_mom.loc[rd_use].dropna()
        if len(row) == 0:
            picks[rd] = []
            continue
        top2 = row.sort_values(ascending=False).head(TOP_ETF).index.tolist()
        picks[rd] = top2
    return picks


def strategy_b_picks(
    stock_mom_panel: pd.DataFrame,  # date × ALL stock momentum (universe)
    rebal_dates: list[pd.Timestamp],
) -> dict[pd.Timestamp, list[str]]:
    """Within ONE industry's constituents, top-5 by momentum at each rebal date."""
    picks = {}
    for rd in rebal_dates:
        if rd not in stock_mom_panel.index:
            prior = stock_mom_panel.index[stock_mom_panel.index <= rd]
            if len(prior) == 0:
                continue
            rd_use = prior[-1]
        else:
            rd_use = rd
        row = stock_mom_panel.loc[rd_use].dropna()
        if len(row) == 0:
            picks[rd] = []
            continue
        top = row.sort_values(ascending=False).head(TOP_STOCKS).index.tolist()
        picks[rd] = top
    return picks


def strategy_c_picks(
    etf_mom: pd.DataFrame,  # ETF momentum (6 ETFs)
    stock_panel_universe: dict,  # industry name -> (date × stock) mom panel
    etf_to_industry: dict,  # etf_code -> industry name
    rebal_dates: list[pd.Timestamp],
) -> dict[pd.Timestamp, list[str]]:
    """Top-2 industries via ETF momentum → 5 stocks from each (10 total)."""
    picks = {}
    for rd in rebal_dates:
        # Snap to ETF date
        if rd not in etf_mom.index:
            prior = etf_mom.index[etf_mom.index <= rd]
            if len(prior) == 0:
                continue
            rd_etf = prior[-1]
        else:
            rd_etf = rd
        # Snap to stock date (might be later than ETF)
        # Find the stock panel date closest to rd
        etf_row = etf_mom.loc[rd_etf].dropna()
        if len(etf_row) == 0:
            picks[rd] = []
            continue
        top2_etfs = etf_row.sort_values(ascending=False).head(TOP_ETF).index.tolist()
        top_industries = [etf_to_industry[e] for e in top2_etfs]
        # For each top industry, also pick top-5 stocks
        chosen_stocks: list[str] = []
        for ind_name in top_industries:
            sp = stock_panel_universe.get(ind_name)
            if sp is None or sp.empty:
                continue
            if rd not in sp.index:
                prior = sp.index[sp.index <= rd]
                if len(prior) == 0:
                    continue
                rd_st = prior[-1]
            else:
                rd_st = rd
            srow = sp.loc[rd_st].dropna()
            if len(srow) == 0:
                continue
            top5 = srow.sort_values(ascending=False).head(TOP_STOCKS).index.tolist()
            chosen_stocks.extend(top5)
        # Dedupe while preserving order (a stock may belong to multiple industries)
        seen = set()
        deduped = [s for s in chosen_stocks if not (s in seen or seen.add(s))]
        picks[rd] = deduped
    return picks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = TEMP_REPORTS_DIR / "industry_etf_vs_stock"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output → {out_dir}")

    # 1. Industry membership
    industry_df = pd.read_parquet(META_INDUSTRY)
    print(f"Industry meta: {industry_df.shape}")

    etf_to_industry = {v: k for k, v in INDUSTRIES.items()}  # code -> name
    industry_to_etf = INDUSTRIES  # name -> code

    # 2. Load ETF close prices (6 ETFs)
    etf_codes = list(INDUSTRIES.values())
    print(f"Loading {len(etf_codes)} ETF close panels ({START} → {END})...")
    etf_close = read_partitioned_panel(
        ETF_DIR, "etf_code", START, END, etf_codes, "close"
    )
    print(
        f"  ETF close panel: {etf_close.shape}, dates {etf_close.index[0]} → {etf_close.index[-1]}"
    )

    # 3. Load HS300
    print("Loading HS300 benchmark...")
    bench_panel = read_partitioned_panel(
        INDEX_DIR, "index_code", START, END, [BENCH], "close"
    )
    bench = bench_panel[BENCH].dropna()
    bench_ret = bench.pct_change().dropna()
    print(f"  HS300: {len(bench_ret)} returns")

    # 4. ETF momentum panel
    print("Computing ETF momentum panel (25d rolling)...")
    etf_mom = rolling_mom_panel(etf_close, MOM_WINDOW)

    # 5. Monthly rebal dates
    trading_days = etf_close.index
    rebal_dates = monthly_rebal_dates(trading_days, START, END)
    print(f"Rebal dates: {len(rebal_dates)}  ({rebal_dates[0]} → {rebal_dates[-1]})")

    # 6. Per-industry load + stock momentum
    industry_stock_panels: dict[str, pd.DataFrame] = {}  # name -> close panel
    industry_stock_mom: dict[str, pd.DataFrame] = {}  # name -> mom panel
    industry_constituents: dict[str, list[str]] = {}

    for ind_name, etf_code in INDUSTRIES.items():
        sw_l1 = ETF_INDUSTRY_MAP[etf_code]
        consts = get_constituents(sw_l1, industry_df)
        industry_constituents[ind_name] = consts
        print(f"\n[{ind_name}] {etf_code} → SW L1 '{sw_l1}': {len(consts)} stocks")
        if not consts:
            continue
        # Load stock close panel
        sp = read_partitioned_panel(STOCK_DIR, "symbol", START, END, consts, "close")
        if sp.empty:
            print(f"  No stock data for {ind_name}")
            continue
        print(f"  Stock panel: {sp.shape}")
        industry_stock_panels[ind_name] = sp
        industry_stock_mom[ind_name] = rolling_mom_panel(sp, MOM_WINDOW)

    # 7. STRATEGY A: ETF rotation across all 6 ETFs
    print("\n" + "=" * 60)
    print("STRATEGY A: Pure ETF rotation (top-2 ETFs / monthly / equal weight)")
    picks_a = strategy_a_picks(etf_mom, rebal_dates)
    # Backtest using ETF closes
    strat_a_ret, turnover_a = backtest_equal_weight(etf_close, rebal_dates, picks_a)
    metrics_a = perf_metrics(strat_a_ret, bench_ret)
    metrics_a["avg_monthly_turnover"] = turnover_a
    print(
        f"  Days: {metrics_a['n_days']}, AnnRet: {metrics_a['ann_ret']:.2%}, "
        f"Sharpe: {metrics_a['sharpe']:.3f}, MaxDD: {metrics_a['max_dd']:.2%}, "
        f"IR: {metrics_a['ir_vs_bench']:.3f}, Turnover: {turnover_a:.3f}"
    )

    # 8. STRATEGY B: per-industry top-5 stock picking
    # We treat this as 6 separate strategies, one per industry.
    strat_b_per_industry: dict[str, dict] = {}
    for ind_name in INDUSTRIES:
        sp_mom = industry_stock_mom.get(ind_name)
        sp_close = industry_stock_panels.get(ind_name)
        if sp_mom is None or sp_close is None:
            continue
        picks_b = strategy_b_picks(sp_mom, rebal_dates)
        strat_ret, turnover = backtest_equal_weight(sp_close, rebal_dates, picks_b)
        m = perf_metrics(strat_ret, bench_ret)
        m["avg_monthly_turnover"] = turnover
        strat_b_per_industry[ind_name] = m
        print(
            f"\n[B | {ind_name}] Days: {m['n_days']}, AnnRet: {m['ann_ret']:.2%}, "
            f"Sharpe: {m['sharpe']:.3f}, MaxDD: {m['max_dd']:.2%}, "
            f"IR: {m['ir_vs_bench']:.3f}, Turnover: {turnover:.3f}"
        )

    # 9. STRATEGY C: composite — top-2 industries via ETF mom → 5 stocks each
    print("\n" + "=" * 60)
    print("STRATEGY C: Composite (top-2 ETF-mom industries × top-5 stocks each)")
    # We need a "universe" stock panel that spans all 6 industries' stocks.
    # Build consolidated close + momentum panels:
    all_constituents = sorted(
        set().union(*[set(s) for s in industry_constituents.values() if s])
    )
    universe_close = read_partitioned_panel(
        STOCK_DIR, "symbol", START, END, all_constituents, "close"
    )
    universe_close = universe_close.loc[
        :, ~universe_close.columns.duplicated(keep="first")
    ]
    # For industry attribution, map each symbol → industry (might belong to multiple; we'll unionize)
    # but strategy C only picks from the top-2 industries' constituent sets,
    # so we can use per-industry mom panels directly.
    # Build a per-symbol-industry index based on the top-2 mapping
    picks_c = strategy_c_picks(
        etf_mom,
        industry_stock_mom,  # per-industry mom panels
        etf_to_industry,  # code -> name  (used in strategy_c_picks)
        rebal_dates,
    )
    # Backtest on consolidated universe close
    strat_c_ret, turnover_c = backtest_equal_weight(
        universe_close, rebal_dates, picks_c
    )
    metrics_c = perf_metrics(strat_c_ret, bench_ret)
    metrics_c["avg_monthly_turnover"] = turnover_c
    print(
        f"  Days: {metrics_c['n_days']}, AnnRet: {metrics_c['ann_ret']:.2%}, "
        f"Sharpe: {metrics_c['sharpe']:.3f}, MaxDD: {metrics_c['max_dd']:.2%}, "
        f"IR: {metrics_c['ir_vs_bench']:.3f}, Turnover: {turnover_c:.3f}"
    )

    # 10. Benchmark
    bench_metrics = perf_metrics(bench_ret, bench_ret)
    print(
        f"\n[HS300]  AnnRet: {bench_metrics['ann_ret']:.2%}, "
        f"Sharpe: {bench_metrics['sharpe']:.3f}, MaxDD: {bench_metrics['max_dd']:.2%}"
    )

    # 11. ── Generate report ──
    report = generate_report(
        metrics_a,
        strat_b_per_industry,
        metrics_c,
        bench_metrics,
        industry_constituents,
        etf_close,
        etf_mom,
        etf_to_industry,
    )
    report_path = out_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport → {report_path}")

    # 12. JSON for further programmatic use
    json_path = out_dir / "result.json"
    json.dump(
        {
            "strategy_a_pure_etf_rotation": metrics_a,
            "strategy_b_per_industry_stock_pick": strat_b_per_industry,
            "strategy_c_composite": metrics_c,
            "benchmark_hs300": bench_metrics,
            "config": {
                "start": START,
                "end": END,
                "mom_window": MOM_WINDOW,
                "top_etf": TOP_ETF,
                "top_stocks": TOP_STOCKS,
                "industries": INDUSTRIES,
                "etf_industry_map": ETF_INDUSTRY_MAP,
            },
            "industry_constituents_count": {
                k: len(v) for k, v in industry_constituents.items()
            },
        },
        json_path.open("w"),
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    print(f"JSON   → {json_path}")

    # 13. Manifest (three-piece output: result.json + report.md + manifest.json)
    import subprocess as _sp

    try:
        git_sha = _sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=_sp.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_sha = "unknown"
    manifest = {
        "run_id": ts,
        "script": "scripts/research/industry_etf_vs_stock_pick.py",
        "command": " ".join(sys.argv),
        "exit_code": 0,
        "git_sha": git_sha,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "start": START,
            "end": END,
            "industries": list(INDUSTRIES.keys()),
            "mom_window": MOM_WINDOW,
            "top_etf": TOP_ETF,
            "top_stocks": TOP_STOCKS,
        },
        "output_dir": str(out_dir),
        "decision": (
            "PLAN_B_USABLE"
            if max(metrics_a["sharpe"], metrics_c["sharpe"]) > 0.5
            else "PLAN_B_FALLBACK_ONLY"
        ),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Manifest → {out_dir / 'manifest.json'}")


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%" if isinstance(x, (int, float)) else "N/A"


def generate_report(
    metrics_a: dict,
    strat_b: dict[str, dict],
    metrics_c: dict,
    bench: dict,
    constituents: dict[str, list[str]],
    etf_close: pd.DataFrame,
    etf_mom: pd.DataFrame,
    etf_to_industry: dict,
) -> str:
    """Build the markdown report."""

    # Wins per industry: B vs A vs C
    sB_avg_ann = (
        float(np.mean([m["ann_ret"] for m in strat_b.values()])) if strat_b else 0.0
    )
    sB_avg_sharpe = (
        float(np.mean([m["sharpe"] for m in strat_b.values()])) if strat_b else 0.0
    )

    # Best strategy per industry
    best_per_industry = {}
    for ind_name, m in strat_b.items():
        cands = {
            "A (ETF rot)": metrics_a["ann_ret"],
            f"B ({ind_name})": m["ann_ret"],
            "C (comp)": metrics_c["ann_ret"],
            "HS300": bench["ann_ret"],
        }
        best = max(cands, key=cands.get)
        best_per_industry[ind_name] = (best, cands)

    # Identify industries where B beats A and C
    b_beats_a_per_industry = {
        k: m["ann_ret"] > metrics_a["ann_ret"] for k, m in strat_b.items()
    }
    b_beats_c_per_industry = {
        k: m["ann_ret"] > metrics_c["ann_ret"] for k, m in strat_b.items()
    }

    title = (
        "# Industry ETF Rotation vs Industry Stock Picking — Comprehensive Comparison"
    )
    lines = [
        title,
        "",
        f"- Period: **{START} → {END}**",
        "- Universe: 6 industry ETFs (信息 / 白酒 / 新能源车 / 银行 / 医药 / 消费)",
        "- Signal: 25-day momentum score (annualized return × R² from linear regression)",
        "- Rebalance: monthly (last trading day of month, equal weight)",
        "- Strategy A: top-2 ETFs by momentum (cross-industry rotation)",
        "- Strategy B: per-industry top-5 stocks by momentum (raw stock pick within a single industry)",
        "- Strategy C: top-2 industries (via ETF mom) → top-5 stocks from each (10-stock basket)",
        "- Benchmark: HS300 (000300.SH)",
        "- No transaction costs; close-to-close daily returns",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "---",
        "",
        "## 1. Headline Comparison",
        "",
        "| Strategy | Ann.Ret | Sharpe | MaxDD | IR vs HS300 | Avg Monthly TO | N_days |",
        "|----------|--------:|------:|------:|------------:|---------------:|------:|",
        f"| **A — Pure ETF rotation** | {metrics_a['ann_ret']:.2%} | {metrics_a['sharpe']:.3f} | {metrics_a['max_dd']:.2%} | {metrics_a['ir_vs_bench']:.3f} | {metrics_a['avg_monthly_turnover']:.3f} | {metrics_a['n_days']} |",
    ]
    for name, m in strat_b.items():
        lines.append(
            f"| **B — Stock pick ({name})** | {m['ann_ret']:.2%} | {m['sharpe']:.3f} | {m['max_dd']:.2%} | {m['ir_vs_bench']:.3f} | {m['avg_monthly_turnover']:.3f} | {m['n_days']} |"
        )
    lines.append(
        f"| **C — Composite (top-2 ind × top-5 stock)** | {metrics_c['ann_ret']:.2%} | {metrics_c['sharpe']:.3f} | {metrics_c['max_dd']:.2%} | {metrics_c['ir_vs_bench']:.3f} | {metrics_c['avg_monthly_turnover']:.3f} | {metrics_c['n_days']} |"
    )
    lines.append(
        f"| HS300 (benchmark) | {bench['ann_ret']:.2%} | {bench['sharpe']:.3f} | {bench['max_dd']:.2%} | — | — | {bench['n_days']} |"
    )
    lines.append("")

    # 2. Per-industry Strategy-B detail
    lines += [
        "---",
        "",
        "## 2. Strategy B per-industry detail",
        "",
        "Strategy B's premise: assume we already **pre-select one industry**; then rank its constituents by 25d momentum and hold the top 5. We're asking: which industries reward stock picking over ETF timing?",
        "",
        "| Industry | N stocks | Ann.Ret | Sharpe | MaxDD | IR | TO |",
        "|----------|--------:|--------:|------:|------:|---:|---:|",
    ]
    for name, m in strat_b.items():
        n = len(constituents.get(name, []))
        lines.append(
            f"| {name} | {n} | {m['ann_ret']:.2%} | {m['sharpe']:.3f} | {m['max_dd']:.2%} | {m['ir_vs_bench']:.3f} | {m['avg_monthly_turnover']:.3f} |"
        )
    lines.append("")

    # Best strategy per industry
    lines += [
        "---",
        "",
        "## 3. Best strategy per industry",
        "",
        "For each industry, which of {A (raw ETF rotation), B (industry-only stock pick), C (composite), HS300} wins on **annualized return**?",
        "",
        "| Industry | A (ETF rot) | B (this ind) | C (comp) | HS300 | **Winner** |",
        "|----------|------------:|-------------:|---------:|------:|:----------|",
    ]
    for ind_name in INDUSTRIES:
        if ind_name not in strat_b:
            continue
        a_ret = metrics_a["ann_ret"]
        b_ret = strat_b[ind_name]["ann_ret"]
        c_ret = metrics_c["ann_ret"]
        hs = bench["ann_ret"]
        cands = {"A": a_ret, "B": b_ret, "C": c_ret, "HS300": hs}
        winner = max(cands, key=cands.get)
        lines.append(
            f"| {ind_name} | {a_ret:.2%} | {b_ret:.2%} | {c_ret:.2%} | {hs:.2%} | **{winner}** |"
        )
    lines += [
        "",
        "**Sharpe version**:",
        "",
        "| Industry | A | B | C | HS300 | **Winner (Sharpe)** |",
        "|----------|---:|---:|---:|------:|:----------|",
    ]
    for ind_name in INDUSTRIES:
        if ind_name not in strat_b:
            continue
        a_sh = metrics_a["sharpe"]
        b_sh = strat_b[ind_name]["sharpe"]
        c_sh = metrics_c["sharpe"]
        hs_sh = bench["sharpe"]
        cands = {"A": a_sh, "B": b_sh, "C": c_sh, "HS300": hs_sh}
        winner = max(cands, key=cands.get)
        lines.append(
            f"| {ind_name} | {a_sh:.3f} | {b_sh:.3f} | {c_sh:.3f} | {hs_sh:.3f} | **{winner}** |"
        )
    lines.append("")

    # 4. Verdicts
    industries_b_beats_a = [n for n, v in b_beats_a_per_industry.items() if v]
    industries_b_beats_c = [n for n, v in b_beats_c_per_industry.items() if v]
    industries_a_beats_c = metrics_a["ann_ret"] > metrics_c["ann_ret"]
    industries_c_beats_a = metrics_c["ann_ret"] > metrics_a["ann_ret"]

    lines += [
        "---",
        "",
        "## 4. Verdicts & α-source identification",
        "",
        "### Which strategy wins overall?",
        "",
        f"- **Strategy A (Pure ETF rot)**:  AnnRet = {metrics_a['ann_ret']:.2%}, Sharpe = {metrics_a['sharpe']:.3f}, MaxDD = {metrics_a['max_dd']:.2%}",
        f"- **Strategy B (avg of 6 industries)**:  AnnRet ≈ {sB_avg_ann:.2%}, Sharpe ≈ {sB_avg_sharpe:.3f}",
        f"- **Strategy C (Composite)**:  AnnRet = {metrics_c['ann_ret']:.2%}, Sharpe = {metrics_c['sharpe']:.3f}, MaxDD = {metrics_c['max_dd']:.2%}",
        f"- **HS300**:  AnnRet = {bench['ann_ret']:.2%}, Sharpe = {bench['sharpe']:.3f}",
        "",
        "### Which industries reward stock picking (B beats A and C)?",
        "",
    ]
    if industries_b_beats_a and industries_b_beats_c:
        for n in industries_b_beats_a:
            if n in industries_b_beats_c:
                lines.append(
                    f"- **{n}**: B > A **and** B > C → industry stock-pick alpha dominates ETF timing here."
                )
    else:
        lines.append("- No industry has B beating both A and C simultaneously.")
    lines.append("")

    lines.append("### Where does pure ETF rotation (A) win?")
    lines.append("")
    a_beats_b_in_all = all(
        metrics_a["ann_ret"] > strat_b[ind]["ann_ret"] for ind in strat_b
    )
    if a_beats_b_in_all and industries_a_beats_c:
        lines.append(
            "- **A is uniformly best**: cross-industry ETF timing dominates stock picking for ALL 6 industries."
        )
    else:
        lines.append("- A beats B in these industries:")
        for n in INDUSTRIES:
            if n in strat_b and metrics_a["ann_ret"] > strat_b[n]["ann_ret"]:
                lines.append(
                    f"  - {n}: A={metrics_a['ann_ret']:.2%} > B={strat_b[n]['ann_ret']:.2%}"
                )
        lines.append("")
        if industries_c_beats_a:
            lines.append(
                "- **C beats A**: composite picks add α over pure ETF rotation."
            )
        else:
            lines.append(
                "- **A beats C**: pure ETF rotation already captures the α, stock selection adds noise."
            )

    lines += [
        "",
        "### Constituents universe size (sanity check)",
        "",
        "| Industry | N stocks (SW L1 source) |",
        "|----------|-----------------------:|",
    ]
    for ind_name, syms in constituents.items():
        sw_l1 = ETF_INDUSTRY_MAP[INDUSTRIES[ind_name]]
        lines.append(f"| {ind_name} | {len(syms)}  (SW L1: {sw_l1}) |")
    lines.append("")

    # 5. Diagnostics
    avg_etf_corr = etf_close.pct_change().corr().mean().mean()
    lines += [
        "---",
        "",
        "## 5. Diagnostics",
        "",
        f"- ETF panel: shape = {etf_close.shape}, date range = {etf_close.index[0].date()} → {etf_close.index[-1].date()}",
        f"- Avg pairwise ETF return correlation: {avg_etf_corr:.3f}  (interpretation: <0.7 → rotations add value; >0.8 → rotations limited)",
        "- ETF momentum stats (mean over time):",
        "",
        "| ETF (industry) | μ(mom) | σ(mom) |",
        "|----------------|-------:|-------:|",
    ]
    for col in etf_mom.columns:
        s = etf_mom[col].dropna()
        if len(s) == 0:
            continue
        lines.append(
            f"| {col} ({etf_to_industry[col]}) | {s.mean():.4f} | {s.std():.4f} |"
        )
    lines += [
        "",
        "## 6. Methodology notes",
        "",
        "1. **Momentum score**: linear regression of last 25 close prices vs `0..24`, then `(slope/intercept)*252 × R²`. This mimics P3's measure.",
        "2. **Rebalance**: last trading day of each month. Holdings stay equal-weighted until next rebal (no drift correction).",
        "3. **Returns**: close-to-close pct-change, computed from the next trading day after rebal. No transaction cost.",
        "4. **Turnover**: `(1/2) Σ|w_new - w_old|` per rebal, averaged across all rebal dates.",
        "5. **Strategy B is per-industry**: we deliberately isolate one industry at a time so we can attribute α to *industry stock picking* alone, not industry rotation.",
        "6. **Strategy C blends**: it does both. If C ≈ A, then stock picking inside the chosen industries doesn't add α. If C > A, stock selection adds α on top of industry timing.",
        "7. **HS300 benchmark**: stored in `data_cache/market_data/daily/index_daily/`, IR computed from daily active returns.",
        "",
        "## 7. Final recommendation",
        "",
    ]
    # Heuristic recommendation
    if (
        metrics_c["sharpe"] > metrics_a["sharpe"]
        and metrics_c["sharpe"] > sB_avg_sharpe
    ):
        lines.append(
            "- **Use C (composite)**: industry ETF timing + intra-industry stock picking combine productively."
        )
    elif metrics_a["sharpe"] > max(metrics_c["sharpe"], sB_avg_sharpe):
        lines.append(
            "- **Use A (pure ETF rotation)**: stock picking adds noise; ETF-level timing is the cleaner α source across these 6 industries."
        )
    elif sB_avg_sharpe > metrics_a["sharpe"]:
        lines.append(
            "- **Use B per-industry where it wins** (see §3); drop the industry rotation step entirely for those industries."
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
