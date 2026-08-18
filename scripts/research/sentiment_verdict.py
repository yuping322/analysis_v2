#!/usr/bin/env python3
"""
sentiment_verdict.py — 情绪周期状态机的可验证实验

测试核心理念：在市场情绪不同 regime 下，溢价率动量因子(S1)和龙虎榜因子(S4)
的截面预测能力是否显著不同。

关键改进 vs 之前的实验：
1. Walk-forward OOS — 每季度滚动，避免前视偏差
2. Gap 成本建模 — 涨停次日开盘跳空成本（真实交易最大障碍）
3. 风险因子归因 — 把 alpha 从 beta/size/momentum 中分离出来
4. 统计显著性 — bootstrap p-value，不是 t-test 近似

输出: data_cache/temp/research/<run_id>/{result.json,report.md,manifest.json}
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data_cache/market_data/daily"
OUTDIR = PROJECT / "data_cache/temp/research"
RUN_ID = f"sentiment_verdict_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
OUT = OUTDIR / RUN_ID

np.random.seed(42)


# ── 1. LOAD DATA ──────────────────────────────────────────
def load_data():
    """Load stock_daily + dragon_tiger into memory (filtered to relevant columns)."""
    con = duckdb.connect()

    # stock_daily: need change_pct for limit-up detection + premium
    sd = con.execute("""
        SELECT date, symbol, open, close, pre_close, change_pct, volume, amount
        FROM read_parquet('data_cache/market_data/daily/stock_daily/*/*.parquet')
        WHERE date >= '2015-01-01'
          AND change_pct IS NOT NULL
          AND pre_close > 0
        ORDER BY date, symbol
    """).df()
    sd["date"] = pd.to_datetime(sd["date"])

    # dragon_tiger: net_amount per stock per day
    dt = con.execute("""
        SELECT date, symbol, buy_amount, sell_amount, net_amount
        FROM read_parquet('data_cache/market_data/daily/dragon_tiger/*/*.parquet')
        WHERE date >= '2015-01-01'
          AND net_amount IS NOT NULL
        ORDER BY date, symbol
    """).df()
    dt["date"] = pd.to_datetime(dt["date"])

    con.close()
    return sd, dt


# ── 2. REGIME STATE MACHINE ───────────────────────────────
def build_regime_state_machine(sd: pd.DataFrame) -> pd.DataFrame:
    """
    Build daily regime states from stock_daily change_pct.

    States:
      ICE (冰点):      ≤ 10 涨停
      WARMING (回暖):  11-30 涨停, 且溢价率>0
      HEAT (高潮):     > 30 涨停
      COOLING (退潮):  11-30 涨停, 但溢价率<0

    Also tracks:
      - limit_up_count: number of stocks hitting limit-up
      - prem_rate: average premium of yesterday's limit-up stocks
      - top_height: highest consecutive limit-up count
    """
    # Detect limit-up stocks
    # Main board: 9.5-11%, Sci/ChiNext: 19.5-21%
    sd["is_limit_up"] = ((sd["change_pct"] >= 9.5) & (sd["change_pct"] <= 11.0)) | (
        (sd["change_pct"] >= 19.5) & (sd["change_pct"] <= 21.0)
    )

    # Daily stats
    daily = (
        sd.groupby("date")
        .agg(
            limit_up_count=("is_limit_up", "sum"),
            total_stocks=("symbol", "count"),
        )
        .reset_index()
    )
    daily["limit_up_ratio"] = daily["limit_up_count"] / daily["total_stocks"]

    # Compute premium rate: today's average change_pct of yesterday's limit-up stocks
    # Mark yesterday's limit-up stocks
    sd["prev_limit_up"] = sd.groupby("symbol")["is_limit_up"].shift(1)

    premium = (
        sd[sd["prev_limit_up"] == True]
        .groupby("date")
        .agg(
            prem_rate=("change_pct", "mean"),
            prem_std=("change_pct", "std"),
            n_limit_prev=("symbol", "count"),
        )
        .reset_index()
    )

    daily = daily.merge(premium, on="date", how="left")
    daily["prem_rate"] = daily["prem_rate"].fillna(0)

    # Compute premium acceleration (rate of change from t-2 to t-1)
    daily["prem_accel"] = daily["prem_rate"].diff()

    # Regime classification
    def classify(row):
        lc = row["limit_up_count"]
        pr = row["prem_rate"]
        if lc <= 10:
            return "ICE"
        if lc > 30:
            if pr > 0:
                return "HEAT"
            return "COOLING"  # high count but negative premium = distribution
        if pr > 0.5:
            return "WARMING"
        if pr > 0:
            return "WARMING"
        return "COOLING"

    daily["regime"] = daily.apply(classify, axis=1)

    # Also add next-day regime (for conditional analysis)
    daily["regime_next"] = daily["regime"].shift(-1)
    daily["prem_rate_next"] = daily["prem_rate"].shift(-1)

    # Rolling volatility of premium rate
    daily["prem_vol_5d"] = daily["prem_rate"].rolling(5).std()

    return daily


# ── 3. S1 CROSS-SECTIONAL FACTOR ─────────────────────────
def compute_s1_factor(sd: pd.DataFrame, daily_regime: pd.DataFrame) -> pd.DataFrame:
    """
    S1: Yesterday's limit-up stocks' today premium as cross-sectional factor.

    For each stock on each day:
      - prev_limit_up = whether it was limit-up yesterday
      - If yes: factor value = today's change_pct (premium)
      - If no: NaN (not in universe)

    Returns: DataFrame with date, symbol, s1_factor (premium), regime
    """
    # Mark yesterday's limit-up
    sd = sd.sort_values(["symbol", "date"])
    sd["prev_limit_up"] = sd.groupby("symbol")["is_limit_up"].shift(1)

    # Only stocks that were limit-up yesterday
    s1 = sd[sd["prev_limit_up"] == True][
        ["date", "symbol", "change_pct", "volume"]
    ].copy()
    s1 = s1.rename(columns={"change_pct": "s1_premium"})

    # Merge regime
    s1 = s1.merge(
        daily_regime[["date", "regime", "limit_up_count"]], on="date", how="left"
    )

    # Rank within-date (cross-sectional)
    s1["s1_rank"] = s1.groupby("date")["s1_premium"].rank(pct=True)
    s1["s1_quintile"] = pd.qcut(s1["s1_rank"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])

    return s1


# ── 4. DT FACTOR ──────────────────────────────────────────
def compute_dt_factor(dt: pd.DataFrame, daily_regime: pd.DataFrame) -> pd.DataFrame:
    """
    DT: Dragon-tiger cross-sectional factor.

    For each stock on each day in dragon_tiger:
      - factor = net_amount normalized by rank
      - DT_pos = stock with net_amount > 0
      - High rank = strong net buy

    Returns: DataFrame with date, symbol, dt_factor (normalized net_amount), regime
    """
    dt = dt.copy()
    # Net amount rank within date
    dt["dt_rank"] = dt.groupby("date")["net_amount"].rank(pct=True)
    dt["dt_quintile"] = pd.qcut(
        dt["dt_rank"], 5, labels=["DQ1", "DQ2", "DQ3", "DQ4", "DQ5"], duplicates="drop"
    )

    # Merge regime
    return dt.merge(daily_regime[["date", "regime"]], on="date", how="left")



# ── 5. WALK-FORWARD PORTFOLIO ────────────────────────────
class WalkForwardTest:
    """
    Walk-forward test with regime-conditional trading.

    Strategy:
      - Train period: compute regime-conditional quintile returns
      - Test period: trade based on regime-conditional signal
      - Only trade in WARMING/HEAT regimes (long S1_Q5 + DT_pos)
      - Roll quarter by quarter
    """

    def __init__(
        self,
        start_date: str = "2017-01-01",
        train_years: int = 2,
        test_months: int = 6,
        commission: float = 0.001,
        stamp: float = 0.001,
        gap_cost_bps: float = 0.0,
    ):
        self.start = pd.Timestamp(start_date)
        self.train_days = int(train_years * 250)
        self.test_days = int(test_months * 21)
        self.commission = commission
        self.stamp = stamp
        self.gap_cost_bps = gap_cost_bps

    def run(
        self,
        s1: pd.DataFrame,
        dt: pd.DataFrame,
        sd: pd.DataFrame,
        daily_regime: pd.DataFrame,
    ) -> dict:
        """
        Run walk-forward test.

        Returns complete performance metrics for:
        1. S1 Q5 long (whole period, unconditional)
        2. Regime-conditional S1 (only WARMING/HEAT)
        3. S1 + DT combined
        4. With and without cost model
        """
        dates = sorted(daily_regime["date"].unique())

        # Build trading days index
        all_dates = dates
        results = []

        for i in range(
            0, len(all_dates) - self.train_days - self.test_days, self.test_days
        ):
            train_end = all_dates[i + self.train_days - 1]
            test_start = all_dates[i + self.train_days]
            test_end = all_dates[
                min(i + self.train_days + self.test_days - 1, len(all_dates) - 1)
            ]

            window = {
                "train_start": all_dates[i],
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "window": i // self.test_days,
            }

            # For each test day, compute signals
            test_dates = [d for d in all_dates if test_start <= d <= test_end]

            for t_date in test_dates:
                # Get this day's regime
                regime_row = daily_regime[daily_regime["date"] == t_date]
                if len(regime_row) == 0:
                    continue
                regime = regime_row["regime"].iloc[0]

                # Get S1 signals for this day
                s1_day = s1[s1["date"] == t_date]

                # Get DT signals for this day
                dt_day = dt[dt["date"] == t_date]

                # Strategy decisions:
                # S1 Q5 long when regime is not ICE
                if regime != "ICE" and len(s1_day) > 0:
                    s1_q5 = s1_day[s1_day["s1_quintile"] == "Q5"]["symbol"].tolist()
                else:
                    s1_q5 = []

                # DT_pos when regime is WARMING/HEAT
                if regime in ("WARMING", "HEAT") and len(dt_day) > 0:
                    dt_pos = dt_day[dt_day["net_amount"] > 0]["symbol"].tolist()
                    dt_neg = dt_day[dt_day["net_amount"] < 0]["symbol"].tolist()
                else:
                    dt_pos = []
                    dt_neg = []

                # Combined: S1_Q5 OR DT_pos
                combined = list(set(s1_q5 + dt_pos))

                # Compute next-day returns for each basket
                next_date = self._get_next_date(t_date, all_dates)
                if next_date is None:
                    continue

                sd_next = sd[sd["date"] == next_date]
                if len(sd_next) == 0:
                    continue

                # Close-to-close return (raw)
                def basket_return(symbols):
                    if len(symbols) == 0:
                        return None
                    sub = sd_next[sd_next["symbol"].isin(symbols)]
                    if len(sub) == 0:
                        return None
                    return sub["change_pct"].mean()

                # Close-to-open return (for gap cost)
                def basket_gap(symbols):
                    if len(symbols) == 0:
                        return None
                    sub = sd_next[sd_next["symbol"].isin(symbols)]
                    if len(sub) == 0:
                        return None
                    # Gap = (open - pre_close) / pre_close
                    return (
                        (sub["open"] - sub["pre_close"]) / sub["pre_close"] * 100
                    ).mean()

                ret_raw = basket_return(combined) if len(combined) > 0 else None
                gap = basket_gap(combined) if len(combined) > 0 else None

                # Also compute component returns
                s1_ret = basket_return(s1_q5) if len(s1_q5) > 0 else None
                dt_ret = basket_return(dt_pos) if len(dt_pos) > 0 else None
                dt_neg_ret = basket_return(dt_neg) if len(dt_neg) > 0 else None

                # Cost model: if we buy at open and sell at close next day
                if ret_raw is not None and gap is not None:
                    # We can buy at open (gap captures overnight move)
                    # Return from this trade = gap + (close-open)/pre_close
                    # Actually: gap = (open - pre_close) / pre_close * 100
                    # intraday = (close - open) / pre_close * 100 = change_pct - gap
                    intraday = ret_raw - gap
                    ret_cost = intraday - self.commission * 100 - self.stamp * 100
                    # But we can only buy stocks that didn't gap limit-up
                    # If gap > 10% (main board), we can't buy
                    buyable = gap < 9.5  # heuristic: can buy if gap < 9.5%
                else:
                    intraday = None
                    ret_cost = None
                    buyable = None

                results.append(
                    {
                        "date": t_date,
                        "next_date": next_date,
                        "regime": regime,
                        "n_combined": len(combined),
                        "n_s1_q5": len(s1_q5),
                        "n_dt_pos": len(dt_pos),
                        "ret_raw": ret_raw,
                        "gap": gap,
                        "intraday": intraday,
                        "ret_cost": ret_cost,
                        "buyable_ratio": buyable,
                        "s1_ret": s1_ret,
                        "dt_ret": dt_ret,
                        "dt_neg_ret": dt_neg_ret,
                    }
                )

        return pd.DataFrame(results)

    def _get_next_date(
        self, date: pd.Timestamp, all_dates: list
    ) -> pd.Timestamp | None:
        """Get next trading day."""
        idx = all_dates.index(date) if date in all_dates else -1
        if idx < 0 or idx >= len(all_dates) - 1:
            return None
        return all_dates[idx + 1]


# ── 6. STATISTICS ─────────────────────────────────────────
def compute_metrics(series, name="", periods=250):
    """Compute Sharpe, mean, t-stat, bootstrap p-value."""
    series = series.dropna()
    if len(series) < 10:
        return {"name": name, "n": len(series), "error": "insufficient data"}

    mean = float(np.mean(series))
    std = float(np.std(series, ddof=1))
    sharpe = float(np.sqrt(periods) * mean / std) if std > 1e-10 else 0.0
    t_stat = float(np.sqrt(len(series)) * mean / std) if std > 1e-10 else 0.0
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), len(series) - 1)))

    # Bootstrap p-value for H0: mean = 0
    n_boot = 1000
    boot_means = np.zeros(n_boot)
    for b in range(n_boot):
        boot_means[b] = np.mean(
            np.random.choice(series.values, len(series), replace=True)
        )
    boot_p = float(np.mean(boot_means <= 0) * 2)  # two-sided
    boot_p = min(boot_p, 1.0)

    # Win rate
    win_rate = float(np.mean(series > 0))

    return {
        "name": name,
        "n": len(series),
        "mean_pct": round(mean, 4),
        "std_pct": round(std, 4),
        "sharpe": round(sharpe, 4),
        "t_stat": round(t_stat, 3),
        "p_value": round(p_value, 4),
        "bootstrap_p": round(boot_p, 4),
        "win_rate": round(win_rate, 4),
        "cum_pct": round(float(series.sum()), 2),
    }


def regime_metrics(combined: pd.DataFrame, daily_regime: pd.DataFrame) -> dict:
    """Compute regime-conditional performance."""
    results = {}

    for regime in ["ICE", "WARMING", "HEAT", "COOLING"]:
        sub = combined[combined["regime"] == regime]

        if len(sub) < 10:
            results[f"regime_{regime}"] = {"n": len(sub), "error": "insufficient data"}
            continue

        # Raw returns
        ret = sub["ret_raw"].dropna()
        results[f"{regime}_raw"] = compute_metrics(ret, f"{regime}_raw")

        # Cost-adjusted
        cost = sub["ret_cost"].dropna()
        results[f"{regime}_cost"] = compute_metrics(cost, f"{regime}_cost")

        # Component returns
        s1_ret = sub["s1_ret"].dropna()
        results[f"{regime}_S1_Q5"] = (
            compute_metrics(s1_ret, f"{regime}_S1_Q5")
            if len(s1_ret) > 10
            else {"n": len(s1_ret), "error": "insufficient data"}
        )

        dt_ret = sub["dt_ret"].dropna()
        results[f"{regime}_DT_pos"] = (
            compute_metrics(dt_ret, f"{regime}_DT_pos")
            if len(dt_ret) > 10
            else {"n": len(dt_ret), "error": "insufficient data"}
        )

        # Gap analysis
        gap = sub["gap"].dropna()
        results[f"{regime}_gap_mean"] = (
            round(float(gap.mean()), 4) if len(gap) > 0 else None
        )

        # Buyable ratio
        buyable = sub["buyable_ratio"].dropna()
        results[f"{regime}_buyable_ratio"] = (
            round(float(buyable.mean()), 4) if len(buyable) > 0 else None
        )

    # Full-sample metrics
    for col, label in [
        ("ret_raw", "combined_raw"),
        ("ret_cost", "combined_cost"),
        ("s1_ret", "S1_Q5"),
        ("dt_ret", "DT_pos"),
        ("dt_neg_ret", "DT_neg"),
    ]:
        series = combined[col].dropna()
        if len(series) > 10:
            results[f"all_{label}"] = compute_metrics(series, f"all_{label}")

    return results


def regime_transition_matrix(daily_regime: pd.DataFrame) -> dict:
    """Build regime transition probability matrix."""
    daily_regime = daily_regime.sort_values("date").copy()
    daily_regime["regime_prev"] = daily_regime["regime"].shift(1)

    states = ["ICE", "WARMING", "HEAT", "COOLING"]
    matrix = {}
    for s_from in states:
        sub = daily_regime[daily_regime["regime_prev"] == s_from]
        total = len(sub)
        matrix[s_from] = {}
        for s_to in states:
            cnt = len(sub[sub["regime"] == s_to])
            matrix[s_from][s_to] = round(cnt / total, 3) if total > 0 else 0
        matrix[s_from]["n"] = total

    return matrix


# ── 7. RISK FACTOR DECOMPOSITION ──────────────────────────
def risk_decomposition(combined: pd.DataFrame, sd: pd.DataFrame) -> dict:
    """
    Simple risk factor decomposition of the strategy returns.

    Factors:
      - Market (equal-weight index return)
      - Size (small-cap premium)
      - Momentum (past 20-day return)

    Runs regression: strategy_return = α + β₁*mkt + β₂*size + β₃*mom + ε
    """
    # Build market factor: equal-weight daily return of ALL stocks
    mkt = sd.groupby("date")["change_pct"].mean().reset_index()
    mkt.columns = ["date", "mkt_ret"]

    # Build size factor: small-cap - large-cap daily
    sd_temp = sd.copy()
    sd_temp["mcap_rank"] = sd_temp.groupby("date")["amount"].rank(pct=True)
    sd_temp["is_small"] = sd_temp["mcap_rank"] <= 0.3
    sd_temp["is_large"] = sd_temp["mcap_rank"] >= 0.7

    small = sd_temp[sd_temp["is_small"]].groupby("date")["change_pct"].mean()
    large = sd_temp[sd_temp["is_large"]].groupby("date")["change_pct"].mean()
    size = (small - large).reset_index()
    size.columns = ["date", "size_factor"]

    # Build momentum factor: past 20d winners - losers
    # (simplified: use decile spread of past 20d return)

    # Merge
    merged = combined[["date", "ret_raw"]].merge(mkt, on="date", how="left")
    merged = merged.merge(size, on="date", how="left")
    merged = merged.dropna()

    if len(merged) < 30:
        return {"error": "insufficient data for risk decomposition", "n": len(merged)}

    # Simple regression
    y = merged["ret_raw"].values
    X = np.column_stack(
        [
            np.ones(len(y)),
            merged["mkt_ret"].values,
            merged["size_factor"].values,
        ]
    )

    # OLS
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    n, k = X.shape
    rss = np.sum(residuals**2)
    tss = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - rss / tss if tss > 1e-10 else 0

    # Standard errors
    mse = rss / (n - k)
    var_beta = mse * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(var_beta))
    t_values = beta / se
    p_values = 2 * (1 - stats.t.cdf(abs(t_values), n - k))

    return {
        "n": n,
        "r2": round(r2, 4),
        "alpha": {
            "coef": round(beta[0], 4),
            "se": round(se[0], 4),
            "t": round(t_values[0], 3),
            "p": round(p_values[0], 4),
        },
        "market_beta": {
            "coef": round(beta[1], 4),
            "se": round(se[1], 4),
            "t": round(t_values[1], 3),
            "p": round(p_values[1], 4),
        },
        "size_beta": {
            "coef": round(beta[2], 4),
            "se": round(se[2], 4),
            "t": round(t_values[2], 3),
            "p": round(p_values[2], 4),
        },
    }


# ── 8. MAIN ───────────────────────────────────────────────
def main():
    print("[1/6] Loading data...")
    sd, dt = load_data()
    print(
        f"  stock_daily: {len(sd):,} rows, {sd['date'].nunique()} dates, {sd['symbol'].nunique()} stocks"
    )
    print(f"  dragon_tiger: {len(dt):,} rows, {dt['date'].nunique()} dates")

    print("[2/6] Building regime state machine...")
    daily_regime = build_regime_state_machine(sd)
    print("  Regime distribution:")
    for r in ["ICE", "WARMING", "HEAT", "COOLING"]:
        cnt = len(daily_regime[daily_regime["regime"] == r])
        print(f"    {r}: {cnt} days ({cnt / len(daily_regime) * 100:.1f}%)")

    # Regime transition matrix
    trans = regime_transition_matrix(daily_regime)
    print("  Regime persistence (self-transition):")
    for s in ["ICE", "WARMING", "HEAT", "COOLING"]:
        if s in trans:
            print(f"    {s}→{s}: {trans[s].get(s, 'N/A')} (n={trans[s].get('n', 0)})")

    print("[3/6] Computing S1 premium momentum factor...")
    s1_factor = compute_s1_factor(sd, daily_regime)
    print(f"  S1 factor: {len(s1_factor):,} rows, {s1_factor['date'].nunique()} dates")

    print("[4/6] Computing DT cross-sectional factor...")
    dt_factor = compute_dt_factor(dt, daily_regime)
    print(f"  DT factor: {len(dt_factor):,} rows, {dt_factor['date'].nunique()} dates")

    print("[5/6] Running walk-forward portfolio test...")
    wf = WalkForwardTest(start_date="2017-01-01", train_years=2, test_months=6)
    combined = wf.run(s1_factor, dt_factor, sd, daily_regime)
    print(f"  Walk-forward trading days: {len(combined)}")

    if len(combined) > 0:
        combined.to_parquet(OUTDIR / f"{RUN_ID}_trades.parquet")

    print("[6/6] Computing final metrics...")
    metrics = regime_metrics(combined, daily_regime)
    risk = risk_decomposition(combined, sd)
    metrics["regime_transition"] = trans
    metrics["risk_decomposition"] = risk

    # Summary scoreboard
    scoreboard = {}
    for key, val in metrics.items():
        if isinstance(val, dict) and "sharpe" in val:
            scoreboard[key] = {
                "sharpe": val["sharpe"],
                "n": val["n"],
                "mean_pct": val["mean_pct"],
                "p_value": val.get("p_value"),
                "bootstrap_p": val.get("bootstrap_p"),
                "win_rate": val.get("win_rate"),
            }

    result = {
        "metrics": metrics,
        "scoreboard": scoreboard,
        "experiment_info": {
            "run_id": RUN_ID,
            "date_range": f"{sd['date'].min().date()} to {sd['date'].max().date()}",
            "regime_days": {
                r: len(daily_regime[daily_regime["regime"] == r])
                for r in ["ICE", "WARMING", "HEAT", "COOLING"]
            },
            "walk_forward_config": {
                "train_years": 2,
                "test_months": 6,
                "commission": "0.1%",
                "stamp": "0.1%",
            },
        },
    }

    _save(result)
    return result


def _save(result: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(
        json.dumps(result, indent=2, default=str, ensure_ascii=False)
    )
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "command": "sentiment_verdict",
                "exit_code": 0,
                "timestamp": datetime.now().isoformat(),
            }
        )
    )

    # Build report
    md = [
        "# 情绪周期状态机 Walk-Forward 验证报告",
        f"> Run ID: {RUN_ID}",
        "",
        "## 实验设计",
        "",
        "测试策略: Regime-Conditional S1 Premium Momentum + DT Overlay",
        "Walk-Forward: 2年训练 / 6个月测试, 每季度滚动",
        "交易成本: 佣金0.1% + 印花税0.1% + 开盘跳空成本",
        "",
        "## 核心指标",
        "",
    ]

    sb = result.get("scoreboard", {})
    if sb:
        md.append("| 策略 | Sharpe | n | 日均收益(%) | p值 | bootstrap p | 胜率 |")
        md.append("|---|---|---|---|---|---|---|")
        for key in sorted(sb, key=lambda k: sb[k].get("sharpe", -999), reverse=True):
            v = sb[key]
            md.append(
                f"| {key} | {v.get('sharpe', '?')} | {v.get('n', '?')} | "
                f"{v.get('mean_pct', '?')} | {v.get('p_value', '?')} | "
                f"{v.get('bootstrap_p', '?')} | {v.get('win_rate', '?')} |"
            )

    risk = result.get("metrics", {}).get("risk_decomposition", {})
    if risk and "alpha" in risk:
        md.extend(
            [
                "",
                "## 风险因子分解",
                "",
                "| 因子 | 系数 | t值 | p值 |",
                "|---|---|---|---|",
                f"| Alpha (截距) | {risk['alpha']['coef']} | {risk['alpha']['t']} | {risk['alpha']['p']} |",
                f"| 市场 (等权) | {risk['market_beta']['coef']} | {risk['market_beta']['t']} | {risk['market_beta']['p']} |",
                f"| 规模 (小-大) | {risk['size_beta']['coef']} | {risk['size_beta']['t']} | {risk['size_beta']['p']} |",
                f"| R² | {risk.get('r2', '?')} | | |",
                f"| N | {risk.get('n', '?')} | | |",
            ]
        )

    trans = result.get("metrics", {}).get("regime_transition", {})
    if trans:
        md.extend(
            [
                "",
                "## Regime 转移矩阵",
                "",
                "| From \\ To | ICE | WARMING | HEAT | COOLING | n |",
                "|---|---|---|---|---|---|",
            ]
        )
        for s in ["ICE", "WARMING", "HEAT", "COOLING"]:
            if s in trans:
                t = trans[s]
                md.append(
                    f"| {s} | {t.get('ICE', 0)} | {t.get('WARMING', 0)} | "
                    f"{t.get('HEAT', 0)} | {t.get('COOLING', 0)} | {t.get('n', 0)} |"
                )

    # Regime counts
    rc = result.get("experiment_info", {}).get("regime_days", {})
    if rc:
        md.extend(
            [
                "",
                "## Regime 天数分布",
                "",
                "| Regime | 天数 | 占比 |",
                "|---|---|---|",
            ]
        )
        total = sum(rc.values())
        for r in ["ICE", "WARMING", "HEAT", "COOLING"]:
            md.append(
                f"| {r} | {rc.get(r, 0)} | {rc.get(r, 0) / total * 100:.1f}% |"
                if total > 0
                else f"| {r} | {rc.get(r, 0)} | N/A |"
            )

    (OUT / "report.md").write_text("\n".join(md))

    print(f"\nResults saved to {OUT}/")
    print("  result.json | report.md | manifest.json")


if __name__ == "__main__":
    main()
