"""
Batch progressive scan on 100 A-share stocks.

For each stock:
  1. Fetch one day's 5-min bar data (via akshare, cached)
  2. Run minute signal scans at HH:00, HH:30 time slices
  3. Record all results to CSV

Output: data/scan_results_20260430.csv + a summary chart.
"""

import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis_v2.timing_engine import TimingEngine
from analysis_v2.timing_engine.minute_orchestrator import MinuteSignalOrchestrator
from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext

os.makedirs("data", exist_ok=True)


class AkshareMinuteSource(AbstractDataSource):
    """Minimal data source returning akshare 5-min bars."""

    def __init__(self):
        self._cache = {}

    def _fetch_minute(self, symbol):
        import akshare as ak
        sym = symbol.replace(".SH", "").replace(".SZ", "").replace(".sh", "").replace(".sz", "")
        prefix = "sh" if sym.startswith("6") else "sz"
        tx_symbol = f"{prefix}{sym}"
        df = ak.stock_zh_a_minute(symbol=tx_symbol, period="5", adjust="")
        if df.empty:
            return pd.DataFrame()
        df = df.rename(columns={"day": "datetime"})
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")
        df.index = pd.DatetimeIndex(df.index)
        df = df[df.index.strftime("%Y-%m-%d") == "2026-04-30"]
        df = df.between_time("09:25", "15:05")
        keep = {"open", "high", "low", "close", "volume", "amount"}
        have = [c for c in keep if c in df.columns]
        df = df[have]
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_index()

    def get_stock_minute(self, symbol, date, freq="5min"):
        if symbol not in self._cache:
            self._cache[symbol] = self._fetch_minute(symbol)
        return self._cache[symbol].copy()

    def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
        return pd.DataFrame()
    def is_available(self): return True

    def get_call_auction(self, symbol, date): raise NotImplementedError
    def get_valuation(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_index_valuation(self, index_symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_financial(self, symbol, table, period="quarterly"): raise NotImplementedError
    def get_finance_indicators(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_dividend(self, symbol): raise NotImplementedError
    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None): raise NotImplementedError
    def get_index_components(self, index_symbol, date): raise NotImplementedError
    def get_industry_daily(self, industry_name, start_date=None, end_date=None): raise NotImplementedError
    def get_industry_list(self, level="sw_l1"): raise NotImplementedError
    def get_industry_classification(self, symbols, level="sw_l1"): raise NotImplementedError
    def get_bond_yield(self, start_date=None, end_date=None): raise NotImplementedError
    def get_market_spot(self, date): raise NotImplementedError
    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None): raise NotImplementedError
    def get_cpi_data(self, start_date=None, end_date=None): raise NotImplementedError
    def get_ppi_data(self, start_date=None, end_date=None): raise NotImplementedError
    def get_pmi_index(self, start_date=None, end_date=None): raise NotImplementedError
    def get_m2_supply(self, start_date=None, end_date=None): raise NotImplementedError
    def get_gdp(self, start_date=None, end_date=None): raise NotImplementedError
    def get_gold_price(self, start_date=None, end_date=None): raise NotImplementedError
    def get_crude_oil(self, start_date=None, end_date=None): raise NotImplementedError
    def get_shibor_rate(self, start_date=None, end_date=None): raise NotImplementedError
    def get_social_financing(self, start_date=None, end_date=None): raise NotImplementedError
    def get_foreign_trade(self, start_date=None, end_date=None): raise NotImplementedError
    def get_currency_exchange_rate(self, start_date=None, end_date=None): raise NotImplementedError
    def get_macro_series(self, indicators, start_date=None, end_date=None): raise NotImplementedError
    def get_money_flow(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_north_money(self, start_date=None, end_date=None): raise NotImplementedError
    def get_north_money_holdings(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_analyst_forecast(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_shareholder_data(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_dragon_tiger_list(self, date): raise NotImplementedError
    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_limit_up_pool(self, date): raise NotImplementedError
    def get_limit_down_pool(self, date): raise NotImplementedError
    def get_limit_stats(self, start_date=None, end_date=None): raise NotImplementedError
    def get_limit_list(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_block_deal(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_block_deal_summary(self, date): raise NotImplementedError
    def get_equity_pledge(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_restricted_release(self, start_date=None, end_date=None): raise NotImplementedError
    def get_goodwill_data(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_repurchase_data(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_performance_forecast(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_performance_express(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_institutional_research(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_concept_list(self): raise NotImplementedError
    def get_concept_constituents(self, concept_code): raise NotImplementedError
    def get_stock_industry(self, symbol): raise NotImplementedError
    def get_name_history(self, symbol): raise NotImplementedError
    def get_st_stocks(self): raise NotImplementedError
    def get_etf_list(self): raise NotImplementedError
    def get_etf_hist(self, symbol, start_date=None, end_date=None, count=None): raise NotImplementedError
    def get_fund_nav(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_convert_bond_list(self): raise NotImplementedError
    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_fund_portfolio(self, fund_code): raise NotImplementedError
    def get_lof_list(self): raise NotImplementedError
    def get_top_shareholders(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_institution_holdings(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_shareholder_changes(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_ah_premium(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_margin_trading(self, symbol, start_date=None, end_date=None): raise NotImplementedError
    def get_trading_calendar(self, start_date=None, end_date=None, count=None): raise NotImplementedError
    def get_stock_info(self, symbol): raise NotImplementedError
    def get_news_sources(self): raise NotImplementedError
    def get_news_data(self, source_id, limit=50): raise NotImplementedError


def main():
    date_str = "2026-04-30"

    # ------------------------------------------------------------------
    # 1. Get 100 A-share stock codes from 沪深300 index constituents
    #    or use akshare to get the full A-share list
    # ------------------------------------------------------------------
    print("Fetching stock list...")
    import akshare as ak
    df_list = ak.stock_zh_a_spot_em()  # real-time A-share snapshot
    all_codes = df_list["代码"].tolist()
    # Filter to SH/SZ main board + 创业板 (avoid BJ, 科创板)
    # Keep stocks that start with 0, 3, 6
    valid = [c for c in all_codes if c.startswith(("0", "3", "6")) and len(c) == 6]
    # Take first 100
    symbols = valid[:100]
    print(f"Got {len(symbols)} stocks (out of {len(valid)} valid)")

    # ------------------------------------------------------------------
    # 2. Scan time slices
    # ------------------------------------------------------------------
    time_slices = ["10:00", "11:00", "13:00", "14:00", "15:00"]

    # ------------------------------------------------------------------
    # 3. Initialize data source
    # ------------------------------------------------------------------
    ds = AkshareMinuteSource()
    DataSourceContext.set_data_source(ds)

    # ------------------------------------------------------------------
    # 4. Run scans
    # ------------------------------------------------------------------
    results = []
    errors = []
    t0 = time.time()

    for idx, symbol in enumerate(symbols, 1):
        start_sym = time.time()

        # Fetch data once per symbol (cached internally)
        raw = ds.get_stock_minute(symbol, date_str)
        n_bars = len(raw)
        if n_bars == 0:
            errors.append({"symbol": symbol, "error": "no data"})
            continue

        price_open = float(raw["open"].iloc[0]) if not raw.empty else None
        price_close = float(raw["close"].iloc[-1]) if not raw.empty else None
        day_return = (price_close - price_open) / price_open if price_open else None

        for time_slice in time_slices:
            engine = TimingEngine(watchlist=[symbol])
            result = engine.run_minute_scan(symbol, date_str, upto_time=time_slice)
            if result is None:
                continue
            summary, decision = result

            results.append({
                "symbol": symbol,
                "seq": idx,
                "n_bars": n_bars,
                "open": round(price_open, 2) if price_open else None,
                "close": round(price_close, 2) if price_close else None,
                "day_return_pct": round(day_return * 100, 2) if day_return else None,
                "upto_time": time_slice,
                "direction": decision.direction,
                "confidence": round(decision.confidence, 4),
                "buy_count": summary.buy_count,
                "sell_count": summary.sell_count,
                "hold_count": summary.hold_count,
                "total_signals": summary.total_signals,
                "buy_score": round(summary.buy_weighted_score, 2),
                "sell_score": round(summary.sell_weighted_score, 2),
            })

        elapsed_sym = time.time() - start_sym
        print(f"  [{idx:3d}/{len(symbols)}] {symbol} "
              f"bars={n_bars} ret={day_return:+.2%} "
              f"({elapsed_sym:.1f}s)")

    total_time = time.time() - t0
    print(f"\nTotal time: {total_time:.0f}s for {len(symbols)} stocks")

    if not results:
        print("No results. Check data source connectivity.")
        return

    # ------------------------------------------------------------------
    # 5. Save CSV
    # ------------------------------------------------------------------
    df_out = pd.DataFrame(results)
    csv_path = "data/scan_results_20260430.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\nSaved {len(df_out)} rows to {csv_path}")

    # Also save JSON for programmatic use
    json_path = "data/scan_results_20260430.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved to {json_path}")

    # Save errors if any
    if errors:
        err_path = "data/scan_errors.json"
        with open(err_path, "w") as f:
            json.dump(errors, f, indent=2, ensure_ascii=False)
        print(f"Errors ({len(errors)}): {err_path}")

    # ------------------------------------------------------------------
    # 6. Summary stats
    # ------------------------------------------------------------------
    print("\n=== SUMMARY (final scan at 15:00) ===")
    final = df_out[df_out["upto_time"] == "15:00"]
    dir_counts = final["direction"].value_counts()
    print(f"Direction distribution at 15:00:")
    for d, c in dir_counts.items():
        print(f"  {d}: {c} stocks")

    bullish = final[final["direction"] == "bullish"]
    bearish = final[final["direction"] == "bearish"]
    neutral = final[final["direction"] == "neutral"]

    stats = {
        "total_stocks": len(symbols),
        "with_data": len(final),
        "bullish_close": len(bullish),
        "bearish_close": len(bearish),
        "neutral_close": len(neutral),
        "avg_confidence_bullish": round(bullish["confidence"].mean(), 4) if len(bullish) else 0,
        "avg_confidence_bearish": round(bearish["confidence"].mean(), 4) if len(bearish) else 0,
        "avg_daily_return_pct": round(final["day_return_pct"].mean(), 2),
    }
    for k, v in stats.items():
        print(f"  {k}: {v}")

    stats_path = "data/scan_summary_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 7. Summary chart
    # ------------------------------------------------------------------
    print("\nGenerating summary chart...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Final direction pie
    ax1 = axes[0, 0]
    colors = {"bullish": "#ef5350", "bearish": "#2196f3", "neutral": "#9e9e9e"}
    dir_counts.plot(kind="pie", ax=ax1,
                    colors=[colors.get(d, "#ccc") for d in dir_counts.index],
                    autopct="%1.0f%%", startangle=90)
    ax1.set_title(f"Final Direction (15:00)\n{len(final)} stocks", fontsize=12)

    # Panel 2: Confidence distribution by direction
    ax2 = axes[0, 1]
    for d in ["bullish", "bearish", "neutral"]:
        subset = final[final["direction"] == d]
        if len(subset):
            ax2.hist(subset["confidence"], bins=20, alpha=0.5,
                     label=d, color=colors.get(d))
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Stock count")
    ax2.set_title("Confidence Distribution by Direction", fontsize=12)
    ax2.legend()

    # Panel 3: Signal count vs direction
    ax3 = axes[1, 0]
    finalsort = final.copy()
    ax3.scatter(finalsort["buy_count"], finalsort["sell_count"],
                c=[colors.get(d) for d in finalsort["direction"]],
                alpha=0.5, s=20)
    max_count = max(finalsort["buy_count"].max(), finalsort["sell_count"].max())
    ax3.plot([0, max_count], [0, max_count], "k--", alpha=0.3)
    ax3.set_xlabel("Buy signal count")
    ax3.set_ylabel("Sell signal count")
    ax3.set_title("Buy vs Sell Signals (15:00)", fontsize=12)
    ax3.grid(True, alpha=0.3)

    # Panel 4: Daily return vs net signal score
    ax4 = axes[1, 1]
    finalsort["net_score"] = finalsort["buy_score"] - finalsort["sell_score"]
    ax4.scatter(finalsort["day_return_pct"], finalsort["net_score"],
                c=[colors.get(d) for d in finalsort["direction"]],
                alpha=0.5, s=20)
    ax4.axhline(y=0, color="gray", linestyle="--", alpha=0.4)
    ax4.axvline(x=0, color="gray", linestyle="--", alpha=0.4)
    ax4.set_xlabel("Daily return (%)")
    ax4.set_ylabel("Net score (buy - sell)")
    ax4.set_title("Return vs Signal Score", fontsize=12)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = "data/scan_summary_20260430.png"
    plt.savefig(chart_path, dpi=150)
    print(f"Chart saved to: {chart_path}")
    plt.close()

    print("\nDone.")


if __name__ == "__main__":
    main()
