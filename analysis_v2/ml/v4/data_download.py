"""
Tushare Pro 数据下载器 — 批量下载因子数据

下载内容：
1. 日频基础指标 (daily_basic) — PE、PB、换手率等
2. 财务指标 (fina_indicator) — 成长、盈利、偿债等 100+ 指标
3. 利润表因子 (fina_mainbz) — 主营业务占比
4. 资金流向 (moneyflow) — 主力净流入
5. 分析师覆盖/预期 (forecast) — 盈利预测

用法::

    python -m analysis_v2.ml.v4.data_download --start 20250101 --end 20260511
    python -m analysis_v2.ml.v4.data_download --start 20240101 --end 20260511 --stocks 000001.SZ,600000.SH
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import tushare as ts
from analysis_v2.core.schemas.daily import DAILY_BASIC, MONEY_FLOW
from analysis_v2.core.schemas.quarterly import FINA_INDICATOR, ANALYST_FORECAST
from analysis_v2.core.store.normalize import normalize_for_storage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# ── 路径配置 ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.parent  # analysis_v2/ml/v4/ → .../analysis_v2/
PROJECT_ROOT = BASE_DIR
CACHE_DIR = PROJECT_ROOT / "data_cache" / "temp" / "ml_v4" / "tushare_pro"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Tushare Token ─────────────────────────────────────────────────────────
TOKEN = os.getenv("ANALYSIS_TUSHARE_TOKEN", "")
if not TOKEN:
    raise RuntimeError("未设置 ANALYSIS_TUSHARE_TOKEN 环境变量")


# ═════════════════════════════════════════════════════════════════════════
#  核心下载函数
# ═════════════════════════════════════════════════════════════════════════


def _get_pro():
    return ts.pro_api(TOKEN)


def get_trade_dates(start: str, end: str) -> list[str]:
    """获取交易日列表。"""
    pro = _get_pro()
    df = pro.trade_cal(start_date=start, end_date=end)
    df = df[df["is_open"] == 1].sort_values("cal_date")
    return df["cal_date"].tolist()


def get_monthly_dates(start: str, end: str) -> list[str]:
    """获取每月末日期列表（用于月度数据采样）。"""
    dates = get_trade_dates(start, end)
    months = {}
    for d in dates:
        ym = d[:6]
        if ym not in months:
            months[ym] = d
    return sorted(months.values())


def _download_daily_basic(pro, date: str) -> pd.DataFrame:
    """日频基础指标（PE、PB、换手率等）。"""
    try:
        df = pro.daily_basic(trade_date=date)
        if df.empty:
            return pd.DataFrame()
        df["trade_date"] = df["trade_date"].astype(str)
        return df
    except Exception as e:
        logger.warning("daily_basic %s 失败: %s", date, e)
        return pd.DataFrame()


def _download_fina_indicator(pro, stock: str, start: str, end: str) -> pd.DataFrame:
    """财务指标（100+ 指标，按报告期）。"""
    try:
        df = pro.fina_indicator(ts_code=stock, start_date=start, end_date=end)
        return df
    except Exception as e:
        logger.warning("fina_indicator %s 失败: %s", stock, e)
        return pd.DataFrame()


def _download_forecast(pro, stock: str, start: str, end: str) -> pd.DataFrame:
    """分析师盈利预测。"""
    try:
        df = pro.forecast(ts_code=stock, start_date=start, end_date=end)
        return df
    except Exception as e:
        logger.warning("forecast %s 失败: %s", stock, e)
        return pd.DataFrame()


def _download_moneyflow(pro, date: str) -> pd.DataFrame:
    """资金流向（主力净流入）。"""
    try:
        df = pro.moneyflow(trade_date=date)
        if df.empty:
            return pd.DataFrame()
        df["trade_date"] = df["trade_date"].astype(str)
        return df
    except Exception as e:
        logger.warning("moneyflow %s 失败: %s", date, e)
        return pd.DataFrame()


def get_all_stocks(pro) -> list[str]:
    """获取全市场股票列表（排除ST、暂停上市等）。"""
    try:
        df = pro.stock_basic(exchange="", list_status="L")
        # 只保留 A 股主板+创业板+科创板
        mask = df["ts_code"].str.endswith((".SH", ".SZ"))
        codes = df[mask]["ts_code"].tolist()
        return codes
    except Exception as e:
        logger.error("获取股票列表失败: %s", e)
        return []


# ═════════════════════════════════════════════════════════════════════════
#  并行批量下载
# ═════════════════════════════════════════════════════════════════════════


def download_daily_basic(start: str, end: str, max_workers: int = 8) -> pd.DataFrame:
    """批量下载日频基础指标。"""
    logger.info("下载日频基础指标: %s ~ %s", start, end)
    pro = _get_pro()
    trade_dates = get_trade_dates(start, end)
    logger.info("交易日数: %d", len(trade_dates))

    all_dfs = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_download_daily_basic, pro, d): d for d in trade_dates}
        for i, fut in enumerate(as_completed(futures)):
            df = fut.result()
            if not df.empty:
                all_dfs.append(df)
            if (i + 1) % 20 == 0:
                logger.info("  进度: %d/%d", i + 1, len(trade_dates))

    if not all_dfs:
        return pd.DataFrame()
    result = pd.concat(all_dfs, ignore_index=True)
    out = CACHE_DIR / "daily_basic.parquet"
    normalize_for_storage(result, schema=DAILY_BASIC.schema, preserve_extra=True).to_parquet(out, index=False)
    logger.info("日频基础指标已保存: %s (%d 行)", out, len(result))
    return result


def download_fina_indicator(start: str, end: str, max_workers: int = 4) -> pd.DataFrame:
    """批量下载财务指标（遍历全市场）。"""
    logger.info("下载财务指标: %s ~ %s", start, end)
    pro = _get_pro()
    stocks = get_all_stocks(pro)
    logger.info("股票数: %d", len(stocks))

    # 限制范围：只下载最近2年的财务数据
    # end_report 取最近8个季度
    all_dfs = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_download_fina_indicator, pro, s, start, end): s for s in stocks}
        done = 0
        for fut in as_completed(futures):
            df = fut.result()
            if not df.empty:
                all_dfs.append(df)
            done += 1
            if done % 100 == 0:
                logger.info("  进度: %d/%d", done, len(stocks))
            time.sleep(0.1)  # 避免限速

    if not all_dfs:
        return pd.DataFrame()
    result = pd.concat(all_dfs, ignore_index=True)
    out = CACHE_DIR / "fina_indicator.parquet"
    normalize_for_storage(result, schema=FINA_INDICATOR.schema, preserve_extra=True).to_parquet(out, index=False)
    logger.info("财务指标已保存: %s (%d 行)", out, len(result))
    return result


def download_moneyflow(start: str, end: str, max_workers: int = 8) -> pd.DataFrame:
    """批量下载资金流向。"""
    logger.info("下载资金流向: %s ~ %s", start, end)
    pro = _get_pro()
    trade_dates = get_trade_dates(start, end)

    all_dfs = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_download_moneyflow, pro, d): d for d in trade_dates}
        for i, fut in enumerate(as_completed(futures)):
            df = fut.result()
            if not df.empty:
                all_dfs.append(df)
            if (i + 1) % 20 == 0:
                logger.info("  进度: %d/%d", i + 1, len(trade_dates))

    if not all_dfs:
        return pd.DataFrame()
    result = pd.concat(all_dfs, ignore_index=True)
    out = CACHE_DIR / "moneyflow.parquet"
    normalize_for_storage(result, schema=MONEY_FLOW.schema, preserve_extra=True).to_parquet(out, index=False)
    logger.info("资金流向已保存: %s (%d 行)", out, len(result))
    return result


def download_forecast(start: str, end: str, max_workers: int = 4) -> pd.DataFrame:
    """批量下载分析师盈利预测。"""
    logger.info("下载分析师盈利预测: %s ~ %s", start, end)
    pro = _get_pro()
    stocks = get_all_stocks(pro)
    logger.info("股票数: %d", len(stocks))

    all_dfs = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_download_forecast, pro, s, start, end): s for s in stocks}
        done = 0
        for fut in as_completed(futures):
            df = fut.result()
            if not df.empty:
                all_dfs.append(df)
            done += 1
            if done % 100 == 0:
                logger.info("  进度: %d/%d", done, len(stocks))
            time.sleep(0.1)

    if not all_dfs:
        return pd.DataFrame()
    result = pd.concat(all_dfs, ignore_index=True)
    out = CACHE_DIR / "forecast.parquet"
    normalize_for_storage(result, schema=ANALYST_FORECAST.schema, preserve_extra=True).to_parquet(out, index=False)
    logger.info("分析师盈利预测已保存: %s (%d 行)", out, len(result))
    return result


# ═════════════════════════════════════════════════════════════════════════
#  因子工程 — 把原始数据转换为截面因子
# ═════════════════════════════════════════════════════════════════════════


def compute_daily_factors(daily_basic_df: pd.DataFrame, trade_date: str) -> pd.DataFrame:
    """从 daily_basic 计算截面因子。"""
    sub = daily_basic_df[daily_basic_df["trade_date"] == trade_date].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["instrument"] = sub["ts_code"].str.replace(".SH", ".XSHG").str.replace(".SZ", ".XSHE")

    # PE、PB、PS、PCF 截面分
    for col in ["pe_ttm", "pb_lf", "ps_ttm", "pcf_ncf_ttm"]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub[f"{col}_rank"] = sub[col].rank(pct=True)  # 0~1 越高越好

    # 换手率（量价同步因子）
    for col in ["turnover_rate", "turnover_rate_f", "volume_ratio", "amount_ratio"]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub[f"{col}_rank"] = sub[col].rank(pct=True)

    # 总市值、流通市值 rank
    for col in ["total_mv", "circ_mv"]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub[f"{col}_rank"] = sub[col].rank(pct=True)

    # 因子列
    factor_cols = [c for c in sub.columns if c.endswith("_rank")]
    out = sub[["instrument", "trade_date"] + factor_cols].copy()
    return out


def compute_moneyflow_factors(moneyflow_df: pd.DataFrame, trade_date: str) -> pd.DataFrame:
    """从资金流向计算截面因子。"""
    sub = moneyflow_df[moneyflow_df["trade_date"] == trade_date].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["instrument"] = sub["ts_code"].str.replace(".SH", ".XSHG").str.replace(".SZ", ".XSHE")

    # 主力净流入率（净流入/成交额）
    for col in ["buy_sm_amount", "buy_md_amount", "buy_lg_amount", "buy_elg_amount",
                "sell_sm_amount", "sell_md_amount", "sell_lg_amount", "sell_elg_amount"]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")

    # 主力净流入 = 大单+特大单净流入
    if "buy_lg_amount" in sub.columns and "sell_lg_amount" in sub.columns:
        sub["main_net_flow"] = (sub["buy_lg_amount"].fillna(0) + sub["buy_elg_amount"].fillna(0)) - \
                               (sub["sell_lg_amount"].fillna(0) + sub["sell_elg_amount"].fillna(0))
        sub["main_net_flow_rank"] = sub["main_net_flow"].rank(pct=True)

    # 小单净流入（反向指标）
    if "buy_sm_amount" in sub.columns and "sell_sm_amount" in sub.columns:
        sub["small_net_flow"] = sub["buy_sm_amount"].fillna(0) - sub["sell_sm_amount"].fillna(0)
        sub["small_net_flow_rank"] = sub["small_net_flow"].rank(pct=True)

    factor_cols = [c for c in sub.columns if c.endswith("_rank")]
    out = sub[["instrument", "trade_date"] + factor_cols].copy()
    return out


def align_fina_indicator(fina_df: pd.DataFrame) -> pd.DataFrame:
    """财务指标对齐到每交易日（取最近一期报告）。"""
    if fina_df.empty:
        return pd.DataFrame()

    # 保留关键因子列
    key_cols = [
        "ts_code", "ann_date", "end_date",
        "eps", "diluted_eps", "total_revenue_ps", "revenue_ps",
        "net_profit_margin", "gross_profit_margin", "roe", "roa",
        "current_ratio", "quick_ratio", "cash_ratio",
        "debt_to_assets", "debt_to_equity",
        "net_profit_growth", "operating_revenue_growth",
        "net_asset_growth", "total_asset_growth",
        "operating_cash_flow_ps", "cash_flow_to_debt",
        "pe", "pb", "ps",
    ]
    # 只保留存在的列
    cols = [c for c in key_cols if c in fina_df.columns]
    sub = fina_df[cols].copy()
    sub = sub.dropna(subset=["end_date"])
    sub["end_date"] = pd.to_datetime(sub["end_date"]).dt.strftime("%Y%m%d")

    # 每只股票取最新一期报告
    sub = sub.sort_values(["ts_code", "end_date"])
    latest = sub.groupby("ts_code").last().reset_index()

    # 数值化
    for col in cols[3:]:
        latest[col] = pd.to_numeric(latest[col], errors="coerce")

    # rank
    for col in cols[3:]:
        if latest[col].notna().sum() > 10:
            latest[f"{col}_rank"] = latest[col].rank(pct=True)

    latest["instrument"] = latest["ts_code"].str.replace(".SH", ".XSHG").str.replace(".SZ", ".XSHE")

    factor_cols = [c for c in latest.columns if c.endswith("_rank")]
    out = latest[["instrument"] + factor_cols].copy()
    return out


# ═════════════════════════════════════════════════════════════════════════
#  主函数
# ═════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Tushare Pro 数据下载")
    parser.add_argument("--start", default="20250101", help="起始日期 YYYYMMDD")
    parser.add_argument("--end", default="20260511", help="结束日期 YYYYMMDD")
    parser.add_argument("--workers", type=int, default=8, help="并发数")
    parser.add_argument("--skip-existing", action="store_true", help="跳过已存在的文件")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Tushare Pro 数据下载")
    logger.info("区间: %s ~ %s", args.start, args.end)
    logger.info("输出: %s", CACHE_DIR)
    logger.info("=" * 60)

    # 1. 日频基础指标
    db_path = CACHE_DIR / "daily_basic.parquet"
    if args.skip_existing and db_path.exists():
        logger.info("跳过 daily_basic (已存在)")
        daily_basic = pd.read_parquet(db_path)
    else:
        daily_basic = download_daily_basic(args.start, args.end, max_workers=args.workers)
    logger.info("daily_basic: %d 行", len(daily_basic) if not daily_basic.empty else 0)

    # 2. 资金流向
    mf_path = CACHE_DIR / "moneyflow.parquet"
    if args.skip_existing and mf_path.exists():
        logger.info("跳过 moneyflow (已存在)")
        moneyflow = pd.read_parquet(mf_path)
    else:
        moneyflow = download_moneyflow(args.start, args.end, max_workers=args.workers)
    logger.info("moneyflow: %d 行", len(moneyflow) if not moneyflow.empty else 0)

    # 3. 财务指标
    fi_path = CACHE_DIR / "fina_indicator.parquet"
    if args.skip_existing and fi_path.exists():
        logger.info("跳过 fina_indicator (已存在)")
        fina_indicator = pd.read_parquet(fi_path)
    else:
        fina_indicator = download_fina_indicator(args.start, args.end, max_workers=4)
    logger.info("fina_indicator: %d 行", len(fina_indicator) if not fina_indicator.empty else 0)

    # 4. 分析师盈利预测
    fc_path = CACHE_DIR / "forecast.parquet"
    if args.skip_existing and fc_path.exists():
        logger.info("跳过 forecast (已存在)")
        forecast = pd.read_parquet(fc_path)
    else:
        forecast = download_forecast(args.start, args.end, max_workers=4)
    logger.info("forecast: %d 行", len(forecast) if not forecast.empty else 0)

    # 因子工程：输出每日因子文件
    trade_dates = get_trade_dates(args.start, args.end)
    fina_aligned = align_fina_indicator(fina_indicator)

    out_factors_dir = CACHE_DIR / "factors"
    out_factors_dir.mkdir(parents=True, exist_ok=True)

    for td in trade_dates:
        out_file = out_factors_dir / f"factors_{td}.csv"
        if args.skip_existing and out_file.exists():
            continue

        # 收集当日因子
        parts = []

        # 1) 日频基础因子
        db_factors = compute_daily_factors(daily_basic, td)
        if not db_factors.empty:
            parts.append(db_factors)

        # 2) 资金流向因子
        mf_factors = compute_moneyflow_factors(moneyflow, td)
        if not mf_factors.empty:
            parts.append(mf_factors)

        # 3) 财务因子（不对齐到日，取最近一期）
        if not fina_aligned.empty:
            fi_out = fina_aligned.copy()
            fi_out["trade_date"] = td
            parts.append(fi_out)

        if not parts:
            continue

        # 合并
        merged = parts[0]
        for p in parts[1:]:
            merged = merged.merge(p, on=["instrument", "trade_date"], how="outer")

        merged.to_csv(out_file, index=False)

        if len(parts) > 1:
            logger.info("  %s: %d 行, %d 列", td, len(merged), len(merged.columns))

    logger.info("=" * 60)
    logger.info("数据下载完成!")
    logger.info("日频因子: %s", out_factors_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
