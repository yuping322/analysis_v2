"""
Progressive minute scan demo with real akshare data.

Fetches one day's 5-min bar data for a stock,
then shows how the voting decision evolves throughout the day.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from datetime import datetime

from analysis_v2.timing_engine import (
    TimingEngine, MINUTE_SIGNAL_WEIGHTS, MINUTE_SIGNALS,
)
from analysis_v2.timing_engine.minute_orchestrator import MinuteSignalOrchestrator
from analysis_v2.signals.base import SignalBase
from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext


class AkshareMinuteSource(AbstractDataSource):
    """Minimal data source that returns real akshare minute data.
    
    Only implements what the minute signals actually need: get_stock_minute.
    """

    def __init__(self, symbol: str, date: str):
        self._symbol = symbol
        self._date = date
        self._cache = {}

    def _fetch_minute(self, symbol: str, date: str, freq: str = "5min") -> pd.DataFrame:
        import akshare as ak
        # Map to akshare format: sh/sz prefix
        symbol_clean = symbol.replace(".SH", "").replace(".SZ", "").replace(".sh", "").replace(".sz", "")
        if symbol_clean.startswith("6"):
            tx_symbol = f"sh{symbol_clean}"
        elif symbol_clean.startswith("0") or symbol_clean.startswith("3"):
            tx_symbol = f"sz{symbol_clean}"
        else:
            tx_symbol = f"sh{symbol_clean}"
        df = ak.stock_zh_a_minute(symbol=tx_symbol, period="5", adjust="")
        if df.empty:
            return pd.DataFrame()
        df = df.rename(columns={"day": "datetime"})
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")
        df.index = pd.DatetimeIndex(df.index)
        # Filter to requested date
        df = df[df.index.strftime("%Y-%m-%d") == date]
        # Filter to market hours (some sources include pre/post market)
        df = df.between_time("09:25", "15:05")
        # Standardize columns
        keep = {"open", "high", "low", "close", "volume", "amount"}
        df = df[[c for c in keep if c in df.columns]]
        # Convert to numeric (akshare returns strings)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_index()

    def get_stock_minute(self, symbol, date, freq="5min"):
        cache_key = f"{symbol}_{date}"
        if cache_key not in self._cache:
            self._cache[cache_key] = self._fetch_minute(symbol, date, freq)
        return self._cache[cache_key].copy()

    def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
        return pd.DataFrame()

    def is_available(self):
        return True

    # Stub all other abstract methods
    def get_call_auction(self, symbol, date):
        raise NotImplementedError
    def get_valuation(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_index_valuation(self, index_symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_financial(self, symbol, table, period="quarterly"):
        raise NotImplementedError
    def get_finance_indicators(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_dividend(self, symbol):
        raise NotImplementedError
    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        raise NotImplementedError
    def get_index_components(self, index_symbol, date):
        raise NotImplementedError
    def get_industry_daily(self, industry_name, start_date=None, end_date=None):
        raise NotImplementedError
    def get_industry_list(self, level="sw_l1"):
        raise NotImplementedError
    def get_industry_classification(self, symbols, level="sw_l1"):
        raise NotImplementedError
    def get_bond_yield(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_market_spot(self, date):
        raise NotImplementedError
    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None):
        raise NotImplementedError
    def get_cpi_data(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_ppi_data(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_pmi_index(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_m2_supply(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_gdp(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_gold_price(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_crude_oil(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_shibor_rate(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_social_financing(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_foreign_trade(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_currency_exchange_rate(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_macro_series(self, indicators, start_date=None, end_date=None):
        raise NotImplementedError
    def get_money_flow(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_north_money(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_north_money_holdings(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_shareholder_data(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_dragon_tiger_list(self, date):
        raise NotImplementedError
    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_limit_up_pool(self, date):
        raise NotImplementedError
    def get_limit_down_pool(self, date):
        raise NotImplementedError
    def get_limit_stats(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_limit_list(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_block_deal(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_block_deal_summary(self, date):
        raise NotImplementedError
    def get_equity_pledge(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_restricted_release(self, start_date=None, end_date=None):
        raise NotImplementedError
    def get_goodwill_data(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_repurchase_data(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_performance_forecast(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_performance_express(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_institutional_research(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_concept_list(self):
        raise NotImplementedError
    def get_concept_constituents(self, concept_code):
        raise NotImplementedError
    def get_stock_industry(self, symbol):
        raise NotImplementedError
    def get_name_history(self, symbol):
        raise NotImplementedError
    def get_st_stocks(self):
        raise NotImplementedError
    def get_etf_list(self):
        raise NotImplementedError
    def get_etf_hist(self, symbol, start_date=None, end_date=None, count=None):
        raise NotImplementedError
    def get_fund_nav(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_convert_bond_list(self):
        raise NotImplementedError
    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_fund_portfolio(self, fund_code):
        raise NotImplementedError
    def get_lof_list(self):
        raise NotImplementedError
    def get_top_shareholders(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_institution_holdings(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_shareholder_changes(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_ah_premium(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_margin_trading(self, symbol, start_date=None, end_date=None):
        raise NotImplementedError
    def get_trading_calendar(self, start_date=None, end_date=None, count=None):
        raise NotImplementedError
    def get_stock_info(self, symbol):
        raise NotImplementedError
    def get_news_sources(self):
        raise NotImplementedError
    def get_news_data(self, source_id, limit=50):
        raise NotImplementedError


def main():
    symbol = "600036"      # 招商银行
    date_str = "2026-04-30"
    
    print(f"Fetching {symbol} minute data for {date_str} from akshare...")
    ds = AkshareMinuteSource(symbol, date_str)
    DataSourceContext.set_data_source(ds)
    
    # Preview the raw data
    raw = ds.get_stock_minute(symbol, date_str)
    if raw.empty:
        print(f"ERROR: No minute data for {symbol} on {date_str}")
        return
    print(f"Got {len(raw)} bars, {raw.index[0]} — {raw.index[-1]}")
    print(f"Price range: {raw['low'].min():.2f} ~ {raw['high'].max():.2f}")
    print()
    
    # Run progressive scan every 30 minutes
    scan_times = []
    scan_results = []
    
    for hour in range(9, 16):
        for minute in [0, 30]:
            time_str = f"{hour:02d}:{minute:02d}"
            if time_str < "09:35" or time_str > "15:00":
                continue
            engine = TimingEngine(watchlist=[symbol])
            result = engine.run_minute_scan(symbol, date_str, upto_time=time_str)
            if result is None:
                continue
            summary, decision = result
            scan_times.append(time_str)
            scan_results.append({
                "time": time_str,
                "direction": decision.direction,
                "confidence": decision.confidence,
                "buy_count": summary.buy_count,
                "sell_count": summary.sell_count,
                "total": summary.total_signals,
                "buy_score": summary.buy_weighted_score,
                "sell_score": summary.sell_weighted_score,
            })
            print(f"  {time_str}  {decision.direction:>8s}  conf={decision.confidence:.1%}  "
                  f"B={summary.buy_count:2d} S={summary.sell_count:2d}  "
                  f"score={summary.buy_weighted_score:.1f}/{summary.sell_weighted_score:.1f}")
    
    print()
    
    # Also run full-day for reference
    engine = TimingEngine(watchlist=[symbol])
    full = engine.run_minute_scan(symbol, date_str)
    if full:
        sf, df = full
        print(f"Full day: {df.direction} conf={df.confidence:.1%}  "
              f"B={sf.buy_count} S={sf.sell_count}")
    
    # Build chart
    print("\nGenerating chart...")
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    
    times = [r["time"] for r in scan_results]
    x = range(len(times))
    
    # Panel 1: Price line
    ax1 = axes[0]
    raw["datetime"] = raw.index
    raw_plot = raw.between_time("09:25", "15:05")
    ax1.plot(raw_plot.index, raw_plot["close"], color="black", linewidth=1.5, label="Close")
    ax1.fill_between(raw_plot.index, raw_plot["low"], raw_plot["high"], alpha=0.15, color="gray")
    ax1.set_ylabel("Price (¥)", fontsize=11)
    ax1.set_title(f"{symbol} (招商银行) — {date_str}  5-min Bars", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Direction & Confidence
    ax2 = axes[1]
    colors = {"bullish": "#ef5350", "bearish": "#2196f3", "neutral": "#9e9e9e"}
    bar_colors = [colors.get(r["direction"], "#9e9e9e") for r in scan_results]
    ax2.bar(x, [r["confidence"] for r in scan_results], color=bar_colors, width=0.7, alpha=0.85)
    ax2.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="50% threshold")
    ax2.set_ylabel("Confidence", fontsize=11)
    ax2.set_ylim(0, 1)
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)
    
    # Annotate direction on bars
    for i, r in enumerate(scan_results):
        dir_label = {"bullish": "BULL", "bearish": "BEAR", "neutral": "—"}.get(r["direction"], "?")
        ax2.text(i, r["confidence"] + 0.02, dir_label, ha="center", fontsize=8, fontweight="bold")
    
    # Panel 3: Buy/Sell signal counts
    ax3 = axes[2]
    ax3.plot(x, [r["buy_count"] for r in scan_results], color="green", marker="o", label="Buy signals")
    ax3.plot(x, [r["sell_count"] for r in scan_results], color="red", marker="x", label="Sell signals")
    ax3.fill_between(x, [r["buy_count"] for r in scan_results], alpha=0.1, color="green")
    ax3.set_ylabel("Signal count", fontsize=11)
    ax3.legend(loc="upper left")
    ax3.grid(True, alpha=0.3)
    
    # Panel 4: Cumulative buy/sell score
    ax4 = axes[3]
    ax4.plot(x, [r["buy_score"] for r in scan_results], color="green", linestyle="--", marker="s", label="Buy score")
    ax4.plot(x, [r["sell_score"] for r in scan_results], color="red", linestyle="--", marker="s", label="Sell score")
    ax4.axhline(y=[r["buy_score"] for r in scan_results][-1] if scan_results else 0,
                color="green", linestyle=":", alpha=0.4)
    ax4.axhline(y=[r["sell_score"] for r in scan_results][-1] if scan_results else 0,
                color="red", linestyle=":", alpha=0.4)
    ax4.set_ylabel("Weighted score", fontsize=11)
    ax4.set_xlabel("Scan time (upto)", fontsize=11)
    ax4.legend(loc="upper left")
    ax4.grid(True, alpha=0.3)
    
    # X-axis labels
    ax4.set_xticks(x)
    ax4.set_xticklabels(times, rotation=45, fontsize=8)
    
    plt.tight_layout()
    out_path = "progressive_minute_scan_demo.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nChart saved to: {out_path}")
    plt.close()


if __name__ == "__main__":
    main()
