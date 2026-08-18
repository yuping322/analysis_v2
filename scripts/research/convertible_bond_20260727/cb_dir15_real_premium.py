"""方向 15 — 方向 10 优化：引入正股日线，真实转股价值溢价套利。

原版方向 10 只用 cb_close 和 conv_price 做近似溢价率。
新版：拉 cb_basic 中所有 stk_code（正股代码）的日线，
计算真实转股价值 = stock_close * (100 / conv_price)
真实溢价率 = (cb_close - 转股价值) / 转股价值 * 100%

策略：
1. 真实溢价率 < -5% → 买入 cb → 转股 → 次日卖 stk
2. 同时监控 YTM（临到期高 YTM + 正股反弹）
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)
STK_CACHE_DIR = CB_CACHE_DIR / "stock_prices"
STK_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _get_env_token() -> str | None:
    return os.environ.get("TUSHARE_TOKEN") or os.environ.get("ANALYSIS_TUSHARE_TOKEN")


def fetch_stock_daily(
    stk_codes: list[str], start: str, end: str, logger
) -> pd.DataFrame:
    """拉正股日线数据 (tushare daily_basic / daily)。"""
    try:
        import tushare as ts
    except ImportError:
        return pd.DataFrame()

    token = _get_env_token()
    if not token:
        logger.error("TUSHARE_TOKEN 未配置")
        return pd.DataFrame()

    pro = ts.pro_api(token)
    all_parts = []

    for _i, stk in enumerate(stk_codes):
        try:
            df = pro.daily(ts_code=stk, start_date=start, end=end)
            if df is not None and not df.empty:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                all_parts.append(df)
        except Exception as e:
            logger.warning(f"  {stk}: ERR {e}")
        time.sleep(0.15)

    if all_parts:
        return pd.concat(all_parts, ignore_index=True)
    return pd.DataFrame()


def compute_conversion_premium(
    daily: pd.DataFrame, universe: pd.DataFrame, stock_df: pd.DataFrame
) -> pd.DataFrame:
    """计算每日真实转股价值溢价率。

    conv_value = stock_close * (100 / conv_price)
    premium = (cb_close - conv_value) / conv_value * 100
    """
    conv_price_map = universe.set_index("ts_code")["conv_price"].to_dict()
    stk_code_map = universe.set_index("ts_code")["stk_code"].to_dict()

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    result_rows = []
    for _, row in daily.iterrows():
        ts_code = row["ts_code"]
        conv_price = conv_price_map.get(ts_code)
        stk_code = stk_code_map.get(ts_code)
        if conv_price is None or pd.isna(conv_price) or conv_price <= 0:
            continue
        if stk_code is None or pd.isna(stk_code):
            continue

        cb_close = row["close"]
        if pd.isna(cb_close) or cb_close <= 0:
            continue

        # 找同日正股 close
        stk_row = stock_df[
            (stock_df["ts_code"] == stk_code)
            & (stock_df["trade_date"] == row["trade_date"])
        ]
        if stk_row.empty:
            continue
        stk_close = stk_row["close"].iloc[0]
        if pd.isna(stk_close) or stk_close <= 0:
            continue

        # 真实转股价值
        conv_value = stk_close * (100.0 / conv_price)
        premium_pct = (cb_close - conv_value) / conv_value * 100.0

        result_rows.append(
            {
                "ts_code": ts_code,
                "trade_date": row["trade_date"],
                "cb_close": float(cb_close),
                "stk_close": float(stk_close),
                "conv_price": float(conv_price),
                "conv_value": float(conv_value),
                "premium_pct": float(premium_pct),
            }
        )

    return pd.DataFrame(result_rows)


def analyze_real_premium_arbitrage(
    premium_df: pd.DataFrame,
    daily: pd.DataFrame,
    threshold: float = -5.0,
    hold_days: int = 10,
) -> dict:
    """真实溢价率 < threshold → 做多 cb → 转股 → 次日卖 stk 的套利。

    由于无法实际做转股操作，这里简化为：
    - 买入 cb 持有 hold_days 后卖出
    - 比较负溢价 vs 正溢价券的收益差异
    """
    premium_df = premium_df.copy()

    # 信号日：true_premium < threshold
    signal = premium_df[premium_df["premium_pct"] < threshold].copy()
    if signal.empty:
        return {"error": "no signals"}

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    daily_by_code = {
        c: df.set_index("trade_date").sort_index() for c, df in daily.groupby("ts_code")
    }

    records = []
    for _, row in signal.iterrows():
        ts_code = row["ts_code"]
        trade_date = row["trade_date"]
        entry_price = row["cb_close"]

        if ts_code not in daily_by_code:
            continue
        bond = daily_by_code[ts_code]
        future = bond[bond.index > trade_date]
        if len(future) < hold_days:
            continue

        hold = future.iloc[:hold_days]
        exit_price = float(hold["close"].iloc[-1])
        exit_date = hold.index[-1]
        ret = exit_price / entry_price - 1

        records.append(
            {
                "ts_code": ts_code,
                "signal_date": trade_date.strftime("%Y-%m-%d"),
                "premium_pct_at_entry": float(row["premium_pct"]),
                "conv_value": float(row["conv_value"]),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "ret": ret,
                "hold_days": (exit_date - trade_date).days,
            }
        )

    if not records:
        return {"error": "no valid arbitrage signals"}

    df = pd.DataFrame(records)
    return {
        "n_signals": len(df),
        "n_unique_bonds": int(df["ts_code"].nunique()),
        "avg_premium_at_entry": float(df["premium_pct_at_entry"].mean()),
        "avg_ret": float(df["ret"].mean()),
        "median_ret": float(df["ret"].median()),
        "hit_rate": float((df["ret"] > 0).mean()),
        "p25": float(df["ret"].quantile(0.25)),
        "p75": float(df["ret"].quantile(0.75)),
        "samples": df.head(20).to_dict("records"),
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir15_real_premium")
    logger = setup_logging("cb_premium2", run.log_path)
    logger.info("方向15: 真实转股价值溢价套利")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    universe = _load_cached("convert_bond_universe")

    if daily is None or universe is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 获取正股代码
    stk_codes = universe["stk_code"].dropna().unique().tolist()
    logger.info(f"需要正股数据: {len(stk_codes)} 券")

    # 检查是否有缓存的正股日线
    stk_cache = CB_CACHE_DIR / "convert_bond_stock_daily.parquet"
    if stk_cache.exists():
        logger.info("使用缓存正股日线")
        stock_df = pd.read_parquet(stk_cache)
    else:
        logger.info("拉取正股日线...")
        stock_df = fetch_stock_daily(stk_codes, start, end, logger)
        if not stock_df.empty:
            stock_df.to_parquet(stk_cache, index=False)
            logger.info(f"正股日线缓存: {len(stock_df)} rows")

    if stock_df.empty:
        logger.error("无正股日线数据")
        run.write_result_json({"phase": "dir15", "error": "no stock data"})
        run.finish(1)
        return 1

    # 计算真实溢价率
    premium_df = compute_conversion_premium(daily, universe, stock_df)
    logger.info(f"有效溢价率记录: {len(premium_df)}")

    if premium_df.empty:
        run.write_result_json({"phase": "dir15", "error": "no premium data"})
        run.finish(1)
        return 1

    # 套利分析
    stats = analyze_real_premium_arbitrage(
        premium_df, daily, threshold=-5.0, hold_days=10
    )

    kill_pass = False
    if "hit_rate" in stats:
        kill_pass = stats["hit_rate"] > 0.55 and stats["avg_ret"] > 0.01

    payload = {
        "phase": "dir15_real_premium",
        "kill_pass": kill_pass,
        "stats": stats,
        "premium_summary": {
            "n_records": len(premium_df),
            "n_bonds": int(premium_df["ts_code"].nunique()),
            "premium_mean": float(premium_df["premium_pct"].mean()),
            "premium_median": float(premium_df["premium_pct"].median()),
            "premium_p25": float(premium_df["premium_pct"].quantile(0.25)),
            "premium_p75": float(premium_df["premium_pct"].quantile(0.75)),
            "pct_neg5": float((premium_df["premium_pct"] < -5).mean()),
            "pct_neg10": float((premium_df["premium_pct"] < -10).mean()),
        },
    }
    run.write_result_json(payload)

    md = [
        "# 方向15 — 真实转股价值溢价套利",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        f"- 有效溢价率记录: {len(premium_df)}",
        f"- 涉及券数: {premium_df['ts_code'].nunique()}",
        f"- 平均溢价率: {payload['premium_summary']['premium_mean']:.2f}%",
        f"- 中位溢价率: {payload['premium_summary']['premium_median']:.2f}%",
        f"- 负溢价 <-5% 占比: {payload['premium_summary']['pct_neg5']:.1%}",
        f"- 负溢价 <-10% 占比: {payload['premium_summary']['pct_neg10']:.1%}",
        "",
    ]
    if "error" not in stats:
        md += [
            f"- 信号数 (premium < -5%): {stats['n_signals']}",
            f"- 平均入场溢价: {stats['avg_premium_at_entry']:.2f}%",
            f"- 10日平均收益: {stats['avg_ret']:.4f}",
            f"- 命中率: {stats['hit_rate']:.1%}",
        ]
    else:
        md.append(f"**错误**: {stats['error']}")

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


if __name__ == "__main__":
    raise SystemExit(main())
