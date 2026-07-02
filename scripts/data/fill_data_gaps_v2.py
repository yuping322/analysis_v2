#!/usr/bin/env python3
"""
数据补全 v2：修复 v1 的 bug，使用正确的 Tushare API 和列映射。

Changes from v1:
  1. money_flow:  使用 ts_code→symbol 映射，net_mf_amount→net_inflow（不是 net_mf_vol）
  2. margin_trading: 使用 margin_detail API（每股票数据，非交易所汇总）
  3. bond_yield:     tushare china_bond_yield 已下线，改用 akshare bond_china_yield
  4. north_money:   现有数据全为 NaN，--force 强制重下所有日期
  5. north_holdings: 优化频率控制，匹配现有 schema（无 _source）
  6. 日期类型：用 pyarrow 统一处理 date32 / timestamp_ns

用法:
  python3 scripts/data/fill_data_gaps_v2.py [--dry-run] [--force]
  --dry-run: 仅检查缺失不下数据
  --force:   north_money 强制重下所有 NaN 文件
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tushare as ts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data_cache" / "market_data" / "daily"
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"
ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()

DRY_RUN = "--dry-run" in sys.argv
FORCE = "--force" in sys.argv
TODAY_SLUG = datetime.now().strftime("%Y-%m-%d")
TUSHARE_SLEEP = 0.35


def get_latest_date(table: str) -> str | None:
    tp = DATA_DIR / table
    if not tp.exists():
        return None
    dates = sorted(
        [d.replace("date=", "") for d in os.listdir(str(tp)) if d.startswith("date=")],
        reverse=True,
    )
    return dates[0] if dates else None


def save_df_arrow(
    table: str,
    date_str: str,
    df: pd.DataFrame,
    date_as_timestamp_ns: bool = False,
) -> bool:
    """用 pyarrow 写 parquet，统一处理 date 类型。"""
    if DRY_RUN:
        return True
    save_dir = DATA_DIR / table / f"date={date_str}"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "data.parquet"
    if save_path.exists() and not FORCE:
        return False

    # 构造 arrow table
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    arrow_table = pa.Table.from_pandas(df, preserve_index=False)

    # 统一 date 列类型
    date_idx = arrow_table.schema.get_field_index("date")
    if date_idx >= 0:
        target_type = pa.timestamp("ns") if date_as_timestamp_ns else pa.date32()
        if arrow_table.field(date_idx).type != target_type:
            arrow_table = arrow_table.set_column(
                date_idx, "date", arrow_table.column(date_idx).cast(target_type)
            )

    try:
        pq.write_table(arrow_table, str(save_path), compression="snappy")
        return True
    except Exception as e:
        log.warning(f"  FAILED to save {save_path}: {e}")
        return False


def normalize_symbol(code: str) -> str:
    if pd.isna(code):
        return code
    code = str(code).strip()
    if "." in code:
        sym, market = code.split(".")
        market = market.upper()
        return {"SZ": f"sz{sym}", "SH": f"sh{sym}", "BJ": f"bj{sym}"}.get(market, code)
    return code


def get_missing_dates_simple(table: str, start_date: str = "2020-01-01") -> list[str]:
    latest = get_latest_date(table)
    if latest and latest >= TODAY_SLUG:
        return []
    actual_start = latest or start_date
    if actual_start >= TODAY_SLUG:
        return []
    tp = DATA_DIR / table
    existing: set[str] = set()
    if tp.exists():
        existing = {
            d.replace("date=", "")
            for d in os.listdir(str(tp))
            if d.startswith("date=")
        }
    missing: list[str] = []
    current = datetime.strptime(actual_start, "%Y-%m-%d") + timedelta(days=1)
    end = datetime.strptime(TODAY_SLUG, "%Y-%m-%d")
    while current <= end:
        ds = current.strftime("%Y-%m-%d")
        if ds not in existing:
            missing.append(ds)
        current += timedelta(days=1)
    return missing


# ── Helper ──
def safe_div(num, den):
    return np.where(den != 0, num / den * 100, np.nan)


# =========================
# 1. money_flow
# =========================
def backfill_money_flow(trading_cal: set[str], missing_dates: list[str]) -> int:
    dates_to_fetch = missing_dates[-90:] if "--history" not in sys.argv else missing_dates
    log.info(f"money_flow: backfilling {len(dates_to_fetch)} dates...")
    total = 0
    for date_str in sorted(dates_to_fetch):
        ts_date = date_str.replace("-", "")
        if ts_date not in trading_cal:
            continue
        try:
            df = pro.moneyflow(trade_date=ts_date)
            if df is None or df.empty:
                continue
            df.rename(columns={"ts_code": "symbol", "trade_date": "date"}, inplace=True)
            df["symbol"] = df["symbol"].apply(normalize_symbol)
            df["date"] = pd.to_datetime(date_str)

            net_inflow = df.get("net_mf_amount", np.nan)
            super_large = df.get("buy_elg_amount", 0) - df.get("sell_elg_amount", 0)
            large = df.get("buy_lg_amount", 0) - df.get("sell_lg_amount", 0)
            medium = df.get("buy_md_amount", 0) - df.get("sell_md_amount", 0)
            small = df.get("buy_sm_amount", 0) - df.get("sell_sm_amount", 0)
            total_amount = (
                df.get("buy_elg_amount", 0) + df.get("buy_lg_amount", 0)
                + df.get("buy_md_amount", 0) + df.get("buy_sm_amount", 0)
                + df.get("sell_elg_amount", 0) + df.get("sell_lg_amount", 0)
                + df.get("sell_md_amount", 0) + df.get("sell_sm_amount", 0)
            )
            result = pd.DataFrame({
                "symbol": df["symbol"], "date": df["date"],
                "net_inflow": net_inflow,
                "super_large_net_inflow": super_large,
                "large_net_inflow": large,
                "medium_net_inflow": medium,
                "small_net_inflow": small,
                "net_inflow_pct": safe_div(net_inflow, total_amount),
                "super_large_net_inflow_pct": safe_div(super_large, total_amount),
                "large_net_inflow_pct": safe_div(large, total_amount),
                "medium_net_inflow_pct": safe_div(medium, total_amount),
                "small_net_inflow_pct": safe_div(small, total_amount),
                "_source": "tushare",
            }).dropna(subset=["symbol"])
            if not result.empty:
                if save_df_arrow("money_flow", date_str, result):
                    log.info(f"  money_flow {date_str}: {len(result)} rows")
                    total += 1
            time.sleep(TUSHARE_SLEEP)
        except Exception as e:
            log.warning(f"  money_flow {date_str}: {e}")
            time.sleep(2)
    log.info(f"money_flow: saved {total} dates")
    return total


# =========================
# 2. margin_trading
# =========================
def backfill_margin_trading(trading_cal: set[str], missing_dates: list[str]) -> int:
    if not missing_dates:
        return 0
    log.info(f"margin_trading: backfilling {len(missing_dates)} dates via margin_detail...")
    total = 0
    for date_str in sorted(missing_dates):
        ts_date = date_str.replace("-", "")
        if ts_date not in trading_cal:
            continue
        try:
            df = pro.margin_detail(trade_date=ts_date)
            if df is None or df.empty:
                continue
            df.rename(columns={
                "ts_code": "symbol", "trade_date": "date",
                "rzye": "margin_balance", "rzmre": "margin_buy",
                "rzche": "margin_repay", "rqye": "short_balance",
                "rqmcl": "short_sell",
            }, inplace=True)
            df["symbol"] = df["symbol"].apply(normalize_symbol)
            df["date"] = pd.to_datetime(date_str)
            result = df[["symbol", "date", "margin_balance", "margin_buy",
                         "margin_repay", "short_balance", "short_sell"]].copy().dropna(subset=["symbol"])
            if not result.empty:
                if save_df_arrow("margin_trading", date_str, result):
                    log.info(f"  margin_trading {date_str}: {len(result)} rows")
                    total += 1
            time.sleep(TUSHARE_SLEEP)
        except Exception as e:
            log.warning(f"  margin_trading {date_str}: {e}")
            time.sleep(2)
    log.info(f"margin_trading: saved {total} dates")
    return total


# =========================
# 3. shibor_rate
# =========================
def backfill_shibor_rate(trading_cal: set[str], missing_dates: list[str]) -> int:
    if not missing_dates:
        return 0
    sd = missing_dates[0].replace("-", "")
    ed = missing_dates[-1].replace("-", "")
    log.info(f"shibor_rate: backfilling {sd} → {ed}...")
    try:
        df = pro.shibor(start_date=sd, end_date=ed)
        if df is None or df.empty:
            return 0
        total = 0
        for _, row in df.iterrows():
            raw = str(row["date"])
            ds = raw[:10] if " " in raw else raw
            result = pd.DataFrame([{
                "date": pd.to_datetime(ds),
                "shibor_overnight": row.get("on", np.nan),
                "shibor_1w": row.get("1w", np.nan),
                "shibor_2w": row.get("2w", np.nan),
                "shibor_1m": row.get("1m", np.nan),
                "shibor_3m": row.get("3m", np.nan),
                "shibor_6m": row.get("6m", np.nan),
                "shibor_9m": row.get("9m", np.nan),
                "shibor_1y": row.get("1y", np.nan),
            }])
            if save_df_arrow("shibor_rate", ds, result):
                total += 1
        log.info(f"shibor_rate: saved {total} dates")
        return total
    except Exception as e:
        log.warning(f"shibor_rate: {e}")
        return 0


# =========================
# 4. bond_yield
# =========================
def backfill_bond_yield(trading_cal: set[str], missing_dates: list[str]) -> int:
    if not missing_dates:
        return 0
    total = 0

    # Method A: akshare bond_china_yield
    try:
        import akshare as ak
        log.info("bond_yield: trying akshare bond_china_yield...")
        df = ak.bond_china_yield()
        if df is not None and not df.empty:
            log.info(f"  bond_china_yield: cols={list(df.columns)}, rows={len(df)}")
            # Filter to only '中债国债收益率曲线' rows
            curve_col = None
            for c in df.columns:
                if "曲线名称" in c or "curve" in c.lower() or "名称" in c:
                    curve_col = c
                    break

            if curve_col:
                df = df[df[curve_col].str.contains("国债", na=False)]
                log.info(f"  after filtering: {len(df)} rows")

            date_col = None
            for c in df.columns:
                if "日期" in c or "date" in c.lower() or "trade" in c.lower():
                    date_col = c
                    break
            if not date_col:
                log.warning("  no date column")
                raise ValueError("no date column")

            # Column mapping: '1年'→yield_1y, '5年'→yield_5y, '10年'→yield_10y, '30年'→yield_30y
            yield_map = {}
            for kw, target in [("1年", "yield_1y"), ("3年", "yield_3y"),
                               ("5年", "yield_5y"), ("7年", "yield_7y"),
                               ("10年", "yield_10y"), ("30年", "yield_30y")]:
                match = [c for c in df.columns if kw in c]
                if match:
                    yield_map[target] = match[0]

            for _, row in df.iterrows():
                raw_d = row[date_col]
                if isinstance(raw_d, (datetime, pd.Timestamp)):
                    ds = raw_d.strftime("%Y-%m-%d")
                elif isinstance(raw_d, str) and len(raw_d) == 8:
                    ds = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}"
                else:
                    ds = str(raw_d)[:10]
                if ds < missing_dates[0] or ds > missing_dates[-1]:
                    continue
                result = pd.DataFrame([{
                    "date": pd.to_datetime(ds),
                    "yield_1y": row.get(yield_map.get("yield_1y", ""), np.nan),
                    "yield_5y": row.get(yield_map.get("yield_5y", ""), np.nan),
                    "yield_10y": row.get(yield_map.get("yield_10y", ""), np.nan),
                    "yield_30y": row.get(yield_map.get("yield_30y", ""), np.nan),
                }])
                if save_df_arrow("bond_yield", ds, result, date_as_timestamp_ns=True):
                    total += 1
            if total > 0:
                log.info(f"bond_yield: saved {total} dates via akshare bond_china_yield")
                return total
    except Exception as e:
        log.warning(f"  akshare bond_china_yield failed: {e}")

    # Method B: akshare bond_zh_us_rate (tried before, returned 0)
    try:
        import akshare as ak
        log.info("bond_yield: trying akshare bond_zh_us_rate...")
        df = ak.bond_zh_us_rate()
        if df is not None and not df.empty:
            log.info(f"  bond_zh_us_rate: cols={list(df.columns)}, rows={len(df)}")
            date_col = "date" if "date" in df.columns else None
            if not date_col:
                for c in df.columns:
                    if "日期" in c or "date" in c.lower():
                        date_col = c
                        break
            if date_col:
                # Find columns with 中国国债
                cn_cols = [c for c in df.columns if "中国" in c and "国债" in c]
                log.info(f"  China treasury columns: {cn_cols}")
                for _, row in df.iterrows():
                    raw_d = row[date_col]
                    if isinstance(raw_d, (datetime, pd.Timestamp)):
                        ds = raw_d.strftime("%Y-%m-%d")
                    else:
                        ds = str(raw_d)[:10]
                    if ds < missing_dates[0] or ds > missing_dates[-1]:
                        continue
                    result = pd.DataFrame([{
                        "date": pd.to_datetime(ds),
                        "yield_1y": row.get("中国国债收益率1年", np.nan) if "中国国债收益率1年" in df.columns else np.nan,
                        "yield_5y": row.get("中国国债收益率5年", np.nan) if "中国国债收益率5年" in df.columns else np.nan,
                        "yield_10y": row.get("中国国债收益率10年", np.nan) if "中国国债收益率10年" in df.columns else np.nan,
                        "yield_30y": np.nan,
                    }])
                    if save_df_arrow("bond_yield", ds, result, date_as_timestamp_ns=True):
                        total += 1
                if total > 0:
                    log.info(f"bond_yield: saved {total} dates via akshare bond_zh_us_rate")
                    return total
    except Exception as e:
        log.warning(f"  akshare bond_zh_us_rate failed: {e}")

    log.warning(f"bond_yield: all sources failed, {len(missing_dates)} dates remain unfilled")
    return total


# =========================
# 5. north_money
# =========================
def backfill_north_money(trading_cal: set[str], missing_dates: list[str]) -> int:
    if not missing_dates:
        return 0
    sd = missing_dates[0].replace("-", "")
    ed = missing_dates[-1].replace("-", "")
    log.info(f"north_money: backfilling {sd} → {ed}...")
    try:
        df = pro.moneyflow_hsgt(start_date=sd, end_date=ed)
        if df is None or df.empty:
            log.warning(f"  No data from moneyflow_hsgt ({sd}-{ed})")
            return 0
        total = 0
        for _, row in df.iterrows():
            raw = str(row["trade_date"])
            ds = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
            result = pd.DataFrame([{
                "date": pd.to_datetime(ds),
                "net_inflow": row.get("north_money", np.nan),
                "sh_north_net_inflow": row.get("hgt", np.nan),
                "sz_north_net_inflow": row.get("sgt", np.nan),
                "north_net_inflow": row.get("north_money", np.nan),
                "south_net_inflow": row.get("south_money", np.nan),
                "_source": "tushare",
            }])
            if save_df_arrow("north_money", ds, result, date_as_timestamp_ns=True):
                total += 1
        log.info(f"north_money: saved {total} dates")
        return total
    except Exception as e:
        log.warning(f"north_money: {e}")
        return 0


def rebackfill_north_money_all(trading_cal: set[str]) -> int:
    log.info("north_money: FORCE mode — re-downloading ALL dates...")
    total = 0
    current = datetime(2020, 1, 1)
    end = datetime.strptime(TODAY_SLUG, "%Y-%m-%d")
    while current < end:
        batch_end = min(current + timedelta(days=180), end)
        ss = current.strftime("%Y%m%d")
        es = batch_end.strftime("%Y%m%d")
        try:
            df = pro.moneyflow_hsgt(start_date=ss, end_date=es)
            if df is not None and not df.empty:
                for _, row in df.iterrows():
                    raw = str(row["trade_date"])
                    ds = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
                    result = pd.DataFrame([{
                        "date": pd.to_datetime(ds),
                        "net_inflow": row.get("north_money", np.nan),
                        "sh_north_net_inflow": row.get("hgt", np.nan),
                        "sz_north_net_inflow": row.get("sgt", np.nan),
                        "north_net_inflow": row.get("north_money", np.nan),
                        "south_net_inflow": row.get("south_money", np.nan),
                        "_source": "tushare",
                    }])
                    if save_df_arrow("north_money", ds, result, date_as_timestamp_ns=True):
                        total += 1
                log.info(f"  batch {ss}-{es}: {len(df)} dates")
            time.sleep(TUSHARE_SLEEP)
        except Exception as e:
            log.warning(f"  batch {ss}-{es}: {e}")
            time.sleep(3)
        current = batch_end + timedelta(days=1)
    log.info(f"north_money: saved {total} dates (full re-download)")
    return total


# =========================
# 6. north_holdings
# =========================
def backfill_north_holdings(trading_cal: set[str], missing_dates: list[str]) -> int:
    if not missing_dates:
        return 0
    dates_to_fetch = sorted(missing_dates)[-30:]
    log.info(f"north_holdings: backfilling {len(dates_to_fetch)} dates (latest 30)...")
    total = 0
    for date_str in dates_to_fetch:
        ts_date = date_str.replace("-", "")
        if ts_date not in trading_cal:
            continue
        try:
            df = pro.hk_hold(trade_date=ts_date)
            if df is None or df.empty:
                continue
            df.rename(columns={
                "ts_code": "symbol", "trade_date": "date",
                "vol": "hold_shares", "ratio": "hold_ratio",
            }, inplace=True)
            df["date"] = pd.to_datetime(date_str)
            df["symbol"] = df["symbol"].apply(normalize_symbol)
            result = pd.DataFrame({
                "symbol": df["symbol"], "date": df["date"],
                "hold_shares": df.get("hold_shares", np.nan),
                "hold_ratio": df.get("hold_ratio", np.nan),
                "hold_amount": np.nan, "change_ratio": np.nan,
            }).dropna(subset=["symbol"])
            if not result.empty:
                if save_df_arrow("north_holdings", date_str, result):
                    log.info(f"  north_holdings {date_str}: {len(result)} rows")
                    total += 1
            time.sleep(TUSHARE_SLEEP)
        except Exception as e:
            log.warning(f"  north_holdings {date_str}: {e}")
            time.sleep(2)
    log.info(f"north_holdings: saved {total} dates")
    return total


# =========================
# 7. etf_hist
# =========================
def backfill_etf_hist(trading_cal: set[str], missing_dates: list[str]) -> int:
    if not missing_dates:
        return 0
    etf_codes = [
        "510300.SH", "510500.SH", "159915.SZ", "588000.SH",
        "510050.SH", "510880.SH", "159949.SZ", "159845.SZ",
        "512100.SH", "159922.SZ",
    ]
    dates_to_fetch = sorted(missing_dates)[-20:]
    log.info(f"etf_hist: backfilling {len(dates_to_fetch)} dates × {len(etf_codes)} ETFs...")
    total = 0
    for date_str in dates_to_fetch:
        ts_date = date_str.replace("-", "")
        if ts_date not in trading_cal:
            continue
        all_rows = []
        for etf_code in etf_codes:
            try:
                d = pro.fund_daily(ts_code=etf_code, start_date=ts_date, end_date=ts_date)
                if d is not None and not d.empty:
                    r = d.iloc[0]
                    all_rows.append({
                        "etf_code": normalize_symbol(etf_code),
                        "date": pd.to_datetime(date_str),
                        "open": r.get("open", np.nan),
                        "high": r.get("high", np.nan),
                        "low": r.get("low", np.nan),
                        "close": r.get("close", np.nan),
                        "volume": r.get("vol", np.nan),
                        "amount": r.get("amount", np.nan),
                    })
            except Exception:
                pass
            time.sleep(0.1)
        if all_rows:
            result = pd.DataFrame(all_rows)
            if save_df_arrow("etf_hist", date_str, result):
                log.info(f"  etf_hist {date_str}: {len(result)} rows")
                total += 1
        time.sleep(TUSHARE_SLEEP)
    log.info(f"etf_hist: saved {total} dates")
    return total


# =========================
# Main
# =========================
def main():
    log.info(f"Data gap backfill v2 (DRY_RUN={DRY_RUN}, FORCE={FORCE})")

    try:
        cal = pro.trade_cal(start_date="20200101", end_date=datetime.now().strftime("%Y%m%d"))
        trading_cal: set[str] = set()
        if cal is not None and not cal.empty:
            if "is_open" in cal.columns:
                trading_cal = set(cal[cal["is_open"] == 1]["cal_date"].tolist())
            else:
                trading_cal = set(cal["cal_date"].tolist())
    except Exception:
        trading_cal = set()
    log.info(f"Trading calendar: {len(trading_cal)} days")

    results: dict[str, int] = {}

    # ─ north_money ─
    if FORCE:
        log.info("--- Force re-download all north_money ---")
        results["north_money"] = rebackfill_north_money_all(trading_cal)
    else:
        nd = get_missing_dates_simple("north_money", start_date="2026-06-30")
        results["north_money"] = backfill_north_money(trading_cal, nd) if nd else 0

    # ─ shibor_rate ─
    sd = get_missing_dates_simple("shibor_rate", start_date="2026-06-22")
    results["shibor_rate"] = backfill_shibor_rate(trading_cal, sd)

    # ─ bond_yield ─
    bd = get_missing_dates_simple("bond_yield", start_date="2026-05-13")
    results["bond_yield"] = backfill_bond_yield(trading_cal, bd)

    # ─ money_flow ─
    md = get_missing_dates_simple("money_flow", start_date="2026-06-20")
    results["money_flow"] = backfill_money_flow(trading_cal, md)

    # ─ margin_trading ─
    mtd = get_missing_dates_simple("margin_trading", start_date="2026-05-01")
    results["margin_trading"] = backfill_margin_trading(trading_cal, mtd)

    # ─ north_holdings ─
    nhd = get_missing_dates_simple("north_holdings", start_date="2026-03-31")
    results["north_holdings"] = backfill_north_holdings(trading_cal, nhd)

    # ─ etf_hist ─
    ehd = get_missing_dates_simple("etf_hist", start_date="2026-06-30")
    results["etf_hist"] = backfill_etf_hist(trading_cal, ehd)

    # ─ Summary ─
    log.info("=" * 60)
    log.info("Backfill summary:")
    for t, c in sorted(results.items()):
        status = f"{'✓' if c > 0 else '—'}"
        log.info(f"  {t:25s}: {c:4d} dates  {status}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
