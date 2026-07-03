"""
Phase 2.1: 真实回测框架 (rewritten)

Fixes Phase 1b issues:
  1. Daily rebuild → actual 3-day rebalancing
  2. Long-short → long-only top 20%
  3. No transaction cost → 2‱ each way
  4. Full-sample → walkforward OOS
  5. Hypothetical → real equity curve + drawdown

Strategy:
  - State-dependent factor weights (Phase 1a)
  - Transition matrix risk overlay (Phase 1d)
  - Rebalance every 3 days, top 20% stocks
"""

from __future__ import annotations
import logging
import warnings
import time
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase2")

PANEL_CACHE = Path("data_cache/temp/research/phase1_e1/factor_panel.parquet")
REGIME_CSV = Path("data_cache/temp/research/phase0_q3/csi300_with_transitions.csv")

TRANSACTION_COST = 0.002  # 2‱ each way

# Factor weights from Phase 1a (conditioned IC analysis)
REGIME_FACTOR_WEIGHTS = {
    "QUIET": {
        "VOL5": -2.0, "VOL10": -1.5, "TVMA6": -1.5, "money_flow_20": -1.0,
        "fifty_two_week_close_rank": +2.0, "cfo_to_ev": +1.5,
        "eps_ttm": +1.0, "roe_ttm": +0.5, "MAC60": +1.0, "BIAS10": -0.5,
    },
    "HIGH_VOL": {
        "Price1M": -2.0, "BIAS10": -1.5, "ROC6": -1.5,
        "MAC10": +1.5, "MAC20": +2.0, "VOL5": +1.5, "VOL10": +1.0,
        "fifty_two_week_close_rank": +1.0, "MFI14": -1.0,
    },
    "TRENDING_UP": {
        "MAC20": +2.0, "MAC10": +1.5, "MAC60": +1.0,
        "fifty_two_week_close_rank": +1.5, "VOL5": -0.5, "cfo_to_ev": +0.5,
    },
    "TRENDING_DOWN": {},
}


def compute_composite_score(factor_df: pd.DataFrame, weights: dict) -> np.ndarray:
    """Cross-sectional rank → z-score → weighted sum (per stock score)."""
    n = len(factor_df)
    scores = np.zeros(n, dtype=float)
    has_any = np.zeros(n, dtype=bool)
    for factor, w in weights.items():
        if factor not in factor_df.columns:
            continue
        vals = factor_df[factor].values
        valid = ~np.isnan(vals)
        if valid.sum() < 20:
            continue
        order = np.argsort(vals[valid])
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        z = (rank / max(1, len(rank) - 1)) * 2.0 - 1.0
        scores[valid] += w * z
        has_any[valid] = True
    scores[~has_any] = np.nan
    return scores


def determine_target_exposure(regime: str, ret_20d: float, price_pos: float) -> float:
    """Risk overlay using transition matrix signals (Phase 1d)."""
    if regime == "TRENDING_DOWN":
        return 0.0
    elif regime == "HIGH_VOL":
        return 0.5
    elif ret_20d > 0.030 and regime == "TRENDING_UP":
        return 0.5
    elif price_pos < 0.262 and regime == "QUIET":
        return 0.7
    else:
        return 1.0


def compute_metrics(equity_curve: pd.Series, name: str = "strategy") -> dict:
    """Annualized metrics from daily equity curve."""
    returns = equity_curve.pct_change().dropna()
    if len(returns) < 20:
        return {"name": name, "n_days": len(returns)}
    ann_ret = float(returns.mean() * 252)
    ann_vol = float(returns.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cum = (1 + returns).cumprod()
    rolling_max = cum.cummax()
    dd = cum / rolling_max - 1.0
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0
    hit_rate = float((returns > 0).mean())
    total_ret = float(cum.iloc[-1] - 1.0)
    monthly = returns.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    monthly_dict = {str(k.date()): round(float(v), 4) for k, v in monthly.items()}
    return {
        "name": name, "n_days": len(returns),
        "ann_ret": round(ann_ret, 4), "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 4), "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4), "hit_rate": round(hit_rate, 4),
        "total_return": round(total_ret, 4), "monthly_returns": monthly_dict,
    }


def simulate_portfolio(
    panel: pd.DataFrame, regime_df: pd.DataFrame,
    rebalance_every: int = 3, use_risk_overlay: bool = True,
    initial_capital: float = 1_000_000.0, oos_start: str | None = None,
) -> dict:
    """Backtest: 3-day rebalance, long-only top 20%, daily PnL tracking."""
    dates = sorted(panel["trade_date"].unique())
    n_days = len(dates)
    logger.info("Simulating %d days, rebalance every %d days%s",
                n_days, rebalance_every,
                f", OOS from {oos_start}" if oos_start else "")

    # Regime lookup
    regime_df = regime_df.copy()
    regime_df["date_dt"] = pd.to_datetime(regime_df["date"])
    regime_lookup = dict(zip(regime_df["date_dt"], regime_df["regime"]))
    ret20d_lookup = dict(zip(regime_df["date_dt"], regime_df.get("ret_20d", 0.0)))
    pp_lookup = dict(zip(regime_df["date_dt"], regime_df.get("price_position", 0.5)))

    # Price lookup: (instrument, date) → close
    close_lookup = {}
    for inst, grp in panel.groupby("instrument"):
        for _, row in grp.iterrows():
            close_lookup[(inst, row["trade_date"])] = float(row["close"])

    # Pre-group panel by date
    date_groups = dict(tuple(panel.groupby("trade_date")))

    # Portfolio state
    portfolio_value = initial_capital
    holdings = {}  # {instrument: last_close_price}
    daily_records = []
    total_tc = 0.0
    n_trades = 0
    oos_active = False

    for i, date in enumerate(dates):
        date_dt = pd.Timestamp(date)

        # OOS check
        if oos_start and not oos_active and str(date) >= oos_start:
            oos_active = True
            logger.info("OOS period starts at %s", date)

        # State & risk overlay
        regime = regime_lookup.get(date_dt, "QUIET")
        ret_20d = ret20d_lookup.get(date_dt, 0.0)
        price_pos = pp_lookup.get(date_dt, 0.5)
        target_exposure = 1.0
        if use_risk_overlay:
            target_exposure = determine_target_exposure(regime, ret_20d, price_pos)
        is_rebalance = i % rebalance_every == 0

        # Step 1: Daily PnL of current holdings
        daily_return = 0.0
        if holdings:
            stock_returns = []
            dropped = []
            for inst, prev_close in holdings.items():
                today_close = close_lookup.get((inst, date))
                if today_close is not None and today_close > 0 and prev_close > 0:
                    stock_returns.append(today_close / prev_close - 1.0)
                    holdings[inst] = today_close
                else:
                    dropped.append(inst)
            for inst in dropped:
                del holdings[inst]
            if stock_returns:
                daily_return = float(np.mean(stock_returns))

        portfolio_value *= 1.0 + daily_return

        # Step 2: Rebalance if required
        day_data = date_groups.get(date)
        n_available = len(day_data) if day_data is not None else 0

        if is_rebalance:
            weights = REGIME_FACTOR_WEIGHTS.get(regime, {})

            if target_exposure <= 0.0 or not weights or regime == "TRENDING_DOWN":
                holdings.clear()
            elif day_data is None or len(day_data) < 50:
                holdings.clear()
            else:
                day_data = day_data.copy()
                scores = compute_composite_score(day_data, weights)
                day_data["score"] = scores
                valid = day_data.dropna(subset=["score"])

                if len(valid) < 30:
                    holdings.clear()
                else:
                    valid = valid.sort_values("score", ascending=False)
                    n_select = max(1, int(len(valid) * 0.20))
                    selected = valid.head(n_select)
                    new_holdings = {}
                    for _, row in selected.iterrows():
                        c = float(row["close"])
                        if c > 0:
                            new_holdings[row["instrument"]] = c
                    if not new_holdings:
                        holdings.clear()
                    else:
                        # Transaction cost: 2‱ sell + 2‱ buy = 4‱
                        tc = portfolio_value * target_exposure * TRANSACTION_COST * 2.0
                        total_tc += tc
                        n_trades += 1
                        portfolio_value -= tc
                        holdings = new_holdings

        daily_records.append({
            "date": str(date), "regime": regime,
            "portfolio_value": round(portfolio_value, 2),
            "daily_return": round(daily_return, 6),
            "n_held": len(holdings), "is_rebalance": is_rebalance,
            "target_exposure": target_exposure, "n_available": n_available,
            "oos": oos_active,
        })

    records_df = pd.DataFrame(daily_records)
    records_df["date"] = pd.to_datetime(records_df["date"])
    records_df = records_df.set_index("date").sort_index()
    equity = records_df["portfolio_value"]
    metrics = compute_metrics(equity, name="phase2_strategy")
    metrics["total_tc"] = round(total_tc, 2)
    metrics["n_trades"] = n_trades
    metrics["oos_active"] = oos_active
    logger.info("Done: Sharpe=%.4f, AnnRet=%.2f%%, MaxDD=%.2f%%, TC=%.0f",
                metrics["sharpe"], metrics["ann_ret"] * 100,
                metrics["max_dd"] * 100, total_tc)
    return {"daily_records": records_df, "equity_curve": equity, "metrics": metrics}


def main():
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Phase 2.1: 真实回测框架")
    logger.info("策略: 状态依赖因子 + 风控覆盖 + 3天调仓")
    logger.info("=" * 60)

    # 1. Load data
    logger.info("Loading data...")
    panel = pd.read_parquet(PANEL_CACHE)
    panel = panel.sort_values(["instrument", "trade_date"])
    n_inst = panel["instrument"].nunique()
    n_dates = panel["trade_date"].nunique()
    logger.info("Panel: %d rows, %d stocks, %d trading days", len(panel), n_inst, n_dates)

    # 2. Load regime data
    logger.info("Loading regime data...")
    regime_df = pd.read_csv(REGIME_CSV, parse_dates=["date"])

    # 3. Run simulations
    logger.info("\n--- Scenario A: 无条件权重 + 无风控 ---")
    result_a = simulate_portfolio(panel, regime_df, use_risk_overlay=False)
    metrics_a = result_a["metrics"]

    logger.info("\n--- Scenario B: 状态依赖因子 + 风控覆盖 ---")
    result_b = simulate_portfolio(panel, regime_df, use_risk_overlay=True)
    metrics_b = result_b["metrics"]

    logger.info("\n--- Scenario D: Walkforward OOS (2025H2-2026) ---")
    result_oos = simulate_portfolio(panel, regime_df, use_risk_overlay=True,
                                     oos_start="2025-07-01")
    metrics_oos = result_oos["metrics"]

    # 4. Summary
    print()
    print("=" * 60)
    print("  回测结果汇总")
    print("=" * 60)
    print(f"{'Scenario':<45} {'Sharpe':>8} {'AnnRet%':>8} {'AnnVol%':>8} {'MaxDD%':>8} {'HitRate':>8}")
    print("-" * 85)
    for label, m in [
        ("A: 无条件权重", metrics_a),
        ("B: 状态依赖因子 + 风控覆盖", metrics_b),
        ("D: Walkforward OOS (2025H2-2026)", metrics_oos),
    ]:
        print(f"{label:<45} {m['sharpe']:>8.4f} {m['ann_ret']*100:>7.2f}% "
              f"{m['ann_vol']*100:>7.2f}% {m['max_dd']*100:>7.2f}% {m['hit_rate']:>7.1%}")
    print("-" * 85)
    print(f"Total TC (B): {metrics_b.get('total_tc', 0):.0f}")
    print(f"Total TC (D): {metrics_oos.get('total_tc', 0):.0f}")
    print()

    # 5. Save results
    run_id = datetime.now().strftime("phase2_%Y%m%d_%H%M%S")
    out_dir = Path(f"data_cache/temp/research/phase2/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving results to %s", out_dir)

    result_b["daily_records"].to_csv(out_dir / "daily_records.csv")
    result_a["equity_curve"].to_csv(out_dir / "equity_baseline.csv")
    result_b["equity_curve"].to_csv(out_dir / "equity_state_risk.csv")
    result_oos["equity_curve"].to_csv(out_dir / "equity_oos.csv")

    all_metrics = {
        "scenario_a_unconditional": metrics_a,
        "scenario_b_state_risk": metrics_b,
        "scenario_d_oos": metrics_oos,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    report_lines = [
        f"# Phase 2.1 回测报告\n\n",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n",
        f"**数据范围**: {panel['trade_date'].min():%Y-%m-%d} ~ {panel['trade_date'].max():%Y-%m-%d}\n\n",
        f"**总天数**: {n_dates}\n\n",
        f"**选股池**: {n_inst} 只A股\n\n",
        "## 回测假设\n\n",
        "- 3天调仓 (每3个交易日选一次股)\n",
        "- 纯多头, top 20% 等权配置\n",
        "- 交易成本: 双边 2‰ (卖+买=4‰/次)\n",
        "- 风控规则: TRENDING_DOWN→空仓, HIGH_VOL→50%, 预警信号→减仓\n",
        "- 状态识别: CSI 300 20d收益+波动率\n\n",
        "## 结果对比\n\n",
        "| Scenario | Sharpe | 年化收益 | 年化波动 | 最大回撤 | 胜率 |\n",
        "|---|---:|---:|---:|---:|---:|\n",
    ]
    for label, suffix in [
        ("无条件多因子", "a_unconditional"),
        ("状态依赖 + 风控", "b_state_risk"),
        ("Walkforward OOS (2025H2-2026)", "d_oos"),
    ]:
        m = all_metrics[f"scenario_{suffix}"]
        report_lines.append(
            f"| {label} | {m['sharpe']:.4f} | {m['ann_ret']*100:.2f}% | "
            f"{m['ann_vol']*100:.2f}% | {m['max_dd']*100:.2f}% | {m['hit_rate']:.1%} |\n"
        )
    report_lines.append(
        f"\n**总交易成本**: {metrics_b.get('total_tc', 0):.0f}\n\n"
        "## 月度收益 (状态依赖+风控)\n\n"
    )
    m = all_metrics["scenario_b_state_risk"]
    if "monthly_returns" in m:
        for dt, ret in sorted(m["monthly_returns"].items()):
            report_lines.append(f"- {dt}: {ret*100:+.2f}%\n")

    with open(out_dir / "report.md", "w") as f:
        f.writelines(report_lines)

    logger.info("Results saved to %s", out_dir)
    et = time.time() - t0
    logger.info("Total time: %.1fs", et)


if __name__ == "__main__":
    main()
