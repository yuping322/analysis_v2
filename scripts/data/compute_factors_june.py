#!/usr/bin/env python3
"""为 6 月补齐 4D 评估所需的因子数据。

从 stock_daily (OHLCV) + stock_valuation 直接计算因子，
写入 factor cache 目录。

缺失的因子文件:
  - factors_technical.parquet    (body_ratio, shadow ratios, close_location_value)
  - factors_risk_factors.parquet (beta_raw_extra, max_drawdown_20)
  - factors_financial.parquet    (size, pb/pe/ps, momentum, close_max_div_min_1m, dividend_yield_ratio)
  - factors_sentiment.parquet    (需要补充 vr)
  - factors_volume.parquet       (需要补充 cmf_20, mawvad, money_flow_20, volume_ratio_20, wvad)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("compute_june_factors")

# 可用的日期（qfq 数据覆盖度好）
GOOD_DATES = [
    "2026-06-08",
    "2026-06-09",
    "2026-06-10",
    "2026-06-11",
    "2026-06-12",
    "2026-06-15",
    "2026-06-16",
    "2026-06-17",
    "2026-06-23",
    "2026-06-24",
    "2026-06-25",
    "2026-06-26",
    "2026-06-29",
    "2026-06-30",
]
# 再往后推
JULY_DATES = ["2026-07-01"]

CACHE_DIR = Path("data_cache/factors/2026")
DAILY_DIR = Path("data_cache/market_data/daily/stock_daily")
VALUATION_DIR = Path("data_cache/market_data/daily/stock_valuation")


def load_qfq_daily(target_date: str, lookback: int = 150) -> pd.DataFrame:
    """加载指定日期的 qfq 行情数据（含 lookback 日的历史数据）。

    返回已排序的 DataFrame，包含多只股票的历史数据。
    """
    import glob

    target = pd.to_datetime(target_date)
    start = target - pd.Timedelta(days=lookback)

    # 收集从 start 到 target 之间的所有交易日目录
    date_dirs = sorted(glob.glob(str(DAILY_DIR / "date=*-*-*")))
    dfs = []
    for d in date_dirs:
        dstr = d.split("=")[1]
        dt = pd.to_datetime(dstr)
        if start <= dt <= target:
            try:
                df = pd.read_parquet(f"{d}/data.parquet")
                # 只保留 qfq 数据
                if "qfq" in df["adjust"].values:
                    df = df[df["adjust"] == "qfq"]
                df["date"] = dt
                dfs.append(df)
            except Exception as e:
                logger.warning("跳过 %s: %s", dstr, e)

    if not dfs:
        raise ValueError(f"没有找到 {target_date} 的行情数据")

    result = pd.concat(dfs, ignore_index=True)
    result = result.sort_values(["symbol", "date"]).reset_index(drop=True)
    logger.info(
        "行情数据: %s ~ %s, %d rows, %d symbols, %d dates",
        result["date"].min().strftime("%m-%d"),
        result["date"].max().strftime("%m-%d"),
        len(result),
        result["symbol"].nunique(),
        result["date"].nunique(),
    )
    return result


def load_valuation(target_date: str) -> pd.DataFrame | None:
    """加载指定日期的估值数据。"""
    fn = VALUATION_DIR / f"date={target_date}" / "data.parquet"
    if not fn.exists():
        logger.warning("估值数据不存在: %s", fn)
        return None
    df = pd.read_parquet(fn)
    df.columns = [c.lower() for c in df.columns]
    df["symbol"] = df["symbol"].str.lower()
    df["date"] = pd.to_datetime(target_date)
    return df


def get_trading_dates(target_date: str, n_days: int = 60) -> set:
    """获取最近的 n 个交易日。"""
    import glob

    dates = sorted(glob.glob(str(DAILY_DIR / "date=*-*-*")))
    date_strs = [d.split("=")[1] for d in dates]
    available = sorted(set(date_strs))
    if target_date not in available:
        return set()
    idx = available.index(target_date)
    return set(available[max(0, idx - n_days + 1) : idx + 1])


def compute_technical(daily: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """计算技术/蜡烛图因子。"""
    td = daily[daily["date"] == pd.to_datetime(target_date)].copy()
    if td.empty:
        return pd.DataFrame()

    hl = td["high"] - td["low"]
    hl = hl.replace(0, np.nan)

    result = td[["date", "symbol"]].copy()
    result["body_ratio"] = (td["close"] - td["open"]).abs() / hl
    max_co = td[["close", "open"]].max(axis=1)
    min_co = td[["close", "open"]].min(axis=1)
    result["upper_shadow_ratio"] = (td["high"] - max_co) / hl
    result["lower_shadow_ratio"] = (min_co - td["low"]) / hl
    result["close_location_value"] = (td["close"] - td["low"]) / hl
    result["close_open_ratio"] = td["close"] / td["open"]
    result["high_low_ratio"] = td["high"] / td["low"]
    return result


def compute_risk_factors(daily: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """计算风险因子（beta, max_drawdown）。"""
    target = pd.to_datetime(target_date)

    # 取最近 130 个自然日（约 90 个交易日）
    window = daily[daily["date"] >= target - pd.Timedelta(days=130)].copy()

    # 计算对数收益率
    window = window.sort_values(["symbol", "date"])
    window["log_return"] = window.groupby("symbol")["close"].transform(
        lambda x: np.log(x / x.shift(1))
    )

    # 市场收益率（全市场等权平均）
    market = (
        window.groupby("date", observed=True)["log_return"]
        .mean()
        .rename("market_return")
    )
    window = window.merge(market, on="date")

    # 截取最近 60 个交易日计算 beta
    beta_win = window[window["date"] >= target - pd.Timedelta(days=90)].copy()

    # 计算 beta（协方差/方差）
    def _beta(g):
        if len(g) < 15:
            return np.nan
        cov = g["log_return"].cov(g["market_return"])
        var = g["market_return"].var()
        return cov / var if var > 0 else np.nan

    beta_s = beta_win.groupby("symbol", observed=True).apply(
        _beta, include_groups=False
    )

    # max_drawdown_20
    dd_win = window[window["date"] >= target - pd.Timedelta(days=30)].copy()

    def _mdd(g):
        if len(g) < 3:
            return np.nan
        rmax = g["close"].cummax()
        dd = (g["close"] - rmax) / rmax
        return dd.min()

    mdd_s = dd_win.groupby("symbol", observed=True).apply(_mdd, include_groups=False)

    # Merge on symbol to align different-length results
    result = pd.DataFrame({"symbol": beta_s.index, "beta_raw_extra": beta_s.values})
    mdd_df = pd.DataFrame({"symbol": mdd_s.index, "max_drawdown_20": mdd_s.values})
    result = result.merge(mdd_df, on="symbol", how="outer")
    result["date"] = pd.to_datetime(target_date)
    return result[["date", "symbol", "beta_raw_extra", "max_drawdown_20"]]


def compute_momentum_close_max(daily: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """计算动量因子和 close_max_div_min_1m。"""
    target = pd.to_datetime(target_date)
    window = daily[daily["date"] <= target].copy()

    # 动量: 3个月累积收益率
    m3_start = target - pd.Timedelta(days=90)
    m6_start = target - pd.Timedelta(days=180)

    def _momentum(g, period_days):
        """计算 period_days 窗口的累积收益率"""
        gp = g[g["date"] >= g["date"].max() - pd.Timedelta(days=period_days)]
        if len(gp) < 5:
            return np.nan
        return gp["close"].iloc[-1] / gp["close"].iloc[0] - 1

    td_data = window[window["date"] == target].copy()
    result = td_data[["date", "symbol"]].copy()

    # momentum = 6个月动量
    momentum_vals = (
        window.groupby("symbol", observed=True)
        .apply(lambda g: _momentum(g, 180), include_groups=False)
        .rename("momentum")
    )
    result = result.merge(momentum_vals.reset_index(), on="symbol", how="left")
    result["date_x"] = pd.to_datetime(target_date)

    # close_max_div_min_1m: 收盘价偏离最近一个月最高/最低的相对位置
    m1_window = window[window["date"] >= target - pd.Timedelta(days=35)].copy()

    def _close_pos(g):
        if len(g) < 5:
            return np.nan
        return (g["close"].iloc[-1] - g["low"].min()) / (
            g["high"].max() - g["low"].min() + 1e-10
        )

    close_pos = (
        m1_window.groupby("symbol", observed=True)
        .apply(_close_pos, include_groups=False)
        .rename("close_max_div_min_1m")
    )
    result = result.merge(close_pos.reset_index(), on="symbol", how="left")

    return result[["date", "symbol", "momentum", "close_max_div_min_1m"]]


def compute_volume_extras(daily: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """计算 volume 额外因子。"""
    target = pd.to_datetime(target_date)
    h = daily.copy()
    h = h.sort_values(["symbol", "date"])

    # cmf_20: Chaikin Money Flow
    h["mf_multiplier"] = (2 * h["close"] - h["high"] - h["low"]) / (
        h["high"] - h["low"]
    ).replace(0, np.nan)
    h["mfv"] = h["volume"] * h["mf_multiplier"]
    h["cmf_20"] = h.groupby("symbol", observed=True)["mfv"].transform(
        lambda x: x.rolling(20, min_periods=5).sum()
    ) / h.groupby("symbol", observed=True)["volume"].transform(
        lambda x: x.rolling(20, min_periods=5).sum()
    )

    # volume_ratio_20
    h["vol_ma_20"] = h.groupby("symbol", observed=True)["volume"].transform(
        lambda x: x.rolling(20, min_periods=5).mean()
    )
    h["volume_ratio_20"] = h["volume"] / h["vol_ma_20"].replace(0, np.nan)

    # wvad (Williams VAD ≈ mfv)
    h["wvad"] = h["mfv"]
    h["mawvad"] = h.groupby("symbol", observed=True)["wvad"].transform(
        lambda x: x.rolling(5, min_periods=2).mean()
    )
    # money_flow_20 (use cmf difference as proxy)
    h["money_flow_20"] = h["cmf_20"]

    td = h[h["date"] == target].copy()
    td["date"] = target

    cols = [
        "date",
        "symbol",
        "cmf_20",
        "mawvad",
        "money_flow_20",
        "volume_ratio_20",
        "wvad",
    ]
    return td[cols]


def compute_vr(daily: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """计算 Volume Ratio (VR)。"""
    target = pd.to_datetime(target_date)
    h = daily.copy()
    h = h.sort_values(["symbol", "date"])

    h["up_vol"] = np.where(h["change"] >= 0, h["volume"], 0)
    h["down_vol"] = np.where(h["change"] < 0, h["volume"], 0)
    h["up_sum"] = h.groupby("symbol", observed=True)["up_vol"].transform(
        lambda x: x.rolling(20, min_periods=5).sum()
    )
    h["down_sum"] = h.groupby("symbol", observed=True)["down_vol"].transform(
        lambda x: x.rolling(20, min_periods=5).sum()
    )
    h["vr"] = h["up_sum"] / h["down_sum"].replace(0, np.nan)

    td = h[h["date"] == target].copy()
    td["date"] = target
    return td[["date", "symbol", "vr"]]


def compute_valuation_size(target_date: str) -> tuple:
    """从估值数据计算 pb/pe/ps/dividend 和 size 因子。"""
    df = load_valuation(target_date)
    if df is None:
        return pd.DataFrame(), pd.DataFrame()

    result = df[["date", "symbol"]].copy()
    for col in ["pe_ratio", "pb_ratio", "ps_ratio"]:
        if col in df.columns:
            result[col] = df[col]

    if "dv_ratio" in df.columns:
        result["dividend_yield_ratio"] = df["dv_ratio"]

    # Size 因子
    if "market_cap" in df.columns:
        mcap = pd.to_numeric(df["market_cap"], errors="coerce")
        valid = mcap > 0
        mcap_valid = mcap[valid]
        if len(mcap_valid) > 10:
            ln_mcap = np.log(mcap_valid)
            z_mean = ln_mcap.mean()
            z_std = ln_mcap.std()

            size_df = df[["date", "symbol"]].copy()
            size_df["natural_log_of_market_cap"] = np.where(valid, np.log(mcap), np.nan)
            size_df["non_linear_size"] = size_df["natural_log_of_market_cap"] ** 2
            size_df["cube_of_size"] = size_df["natural_log_of_market_cap"] ** 3
        else:
            size_df = df[["date", "symbol"]].copy()
            size_df["natural_log_of_market_cap"] = np.nan
            size_df["non_linear_size"] = np.nan
            size_df["cube_of_size"] = np.nan
    else:
        size_df = df[["date", "symbol"]].copy()
        size_df["natural_log_of_market_cap"] = np.nan
        size_df["non_linear_size"] = np.nan
        size_df["cube_of_size"] = np.nan

    return result, size_df


def get_existing_columns(target_date: str) -> set:
    """获取目标日期已有的因子列。"""
    d = CACHE_DIR / target_date
    if not d.exists():
        return set()
    cols = set()
    for f in d.glob("factors_*.parquet"):
        try:
            pf = pd.read_parquet(f)
            cols.update(c for c in pf.columns if c not in ("date", "symbol"))
        except Exception:
            pass
    return cols


def write_factor_file(df: pd.DataFrame, target_date: str, file_name: str):
    """写入因子 parquet 文件。"""
    d = CACHE_DIR / target_date
    d.mkdir(parents=True, exist_ok=True)
    fn = d / file_name
    df = df.reset_index(drop=True)

    # 如果有同名文件，按列合并（outer merge on date+symbol），
    # 绝不用 concat+dedup：薄新行会把旧行的其他列全冲成 NaN
    if fn.exists():
        try:
            existing = pd.read_parquet(fn)
            new_cols = [c for c in df.columns if c not in ("date", "symbol")]
            merged = existing.merge(
                df,
                on=["date", "symbol"],
                how="outer",
                suffixes=("", "__new"),
            )
            for col in new_cols:
                new_col = col + "__new"
                if new_col in merged.columns:
                    if col in merged.columns:
                        mask = merged[new_col].notna()
                        merged.loc[mask, col] = merged.loc[mask, new_col]
                        merged = merged.drop(columns=[new_col])
                    else:
                        merged = merged.rename(columns={new_col: col})
            merged = merged.sort_values(["symbol"]).reset_index(drop=True)
            merged.to_parquet(fn, index=False)
            logger.info("  合并写入 %s: %d rows (已有 + 新增)", fn.name, len(merged))
        except Exception as e:
            logger.warning("  合并失败，直接覆盖 %s: %s", fn.name, e)
            df.to_parquet(fn, index=False)
    else:
        df.to_parquet(fn, index=False)
        logger.info("  写入 %s: %d rows", fn.name, len(df))


def render_date_for_date(target_date: str):
    """为目标日期计算所有缺失的因子。"""
    logger.info("=" * 60)
    logger.info("处理 %s", target_date)
    logger.info("=" * 60)

    existing_cols = get_existing_columns(target_date)
    logger.info("已有因子: %d columns", len(existing_cols))

    # 判断需要计算哪些因子
    needs_technical = not any(
        c in existing_cols for c in ["body_ratio", "close_location_value"]
    )
    needs_risk = not any(
        c in existing_cols for c in ["beta_raw_extra", "max_drawdown_20"]
    )
    needs_momentum = not any(
        c in existing_cols for c in ["momentum", "close_max_div_min_1m"]
    )
    needs_volume_extras = not any(
        c in existing_cols for c in ["cmf_20", "volume_ratio_20"]
    )
    needs_vr = "vr" not in existing_cols
    needs_valuation = not any(c in existing_cols for c in ["pb_ratio", "pe_ratio"])

    if not any(
        [
            needs_technical,
            needs_risk,
            needs_momentum,
            needs_volume_extras,
            needs_vr,
            needs_valuation,
        ]
    ):
        logger.info("  所有因子已存在，跳过")
        return

    # 加载行情数据
    daily = None
    if (
        needs_technical
        or needs_risk
        or needs_momentum
        or needs_volume_extras
        or needs_vr
    ):
        try:
            daily = load_qfq_daily(target_date)
        except ValueError as e:
            logger.error("  跳过 %s: %s", target_date, e)
            return

    # --- 计算各因子组 ---
    # 1. Technical (蜡烛图因子)
    if needs_technical and daily is not None:
        tech_df = compute_technical(daily, target_date)
        if not tech_df.empty:
            write_factor_file(tech_df, target_date, "factors_technical.parquet")

    # 2. Risk factors (beta, max_drawdown)
    if needs_risk and daily is not None:
        risk_df = compute_risk_factors(daily, target_date)
        if not risk_df.empty:
            write_factor_file(risk_df, target_date, "factors_risk_factors.parquet")

    # 3. Momentum + close_max
    if needs_momentum and daily is not None:
        mom_df = compute_momentum_close_max(daily, target_date)
        if not mom_df.empty:
            write_factor_file(mom_df, target_date, "factors_financial.parquet")

    # 4. Volume extras
    if needs_volume_extras and daily is not None:
        vol_df = compute_volume_extras(daily, target_date)
        if not vol_df.empty:
            write_factor_file(vol_df, target_date, "factors_volume.parquet")

    # 5. VR
    if needs_vr and daily is not None:
        vr_df = compute_vr(daily, target_date)
        if not vr_df.empty:
            write_factor_file(vr_df, target_date, "factors_sentiment.parquet")

    # 6. Valuation + Size
    if needs_valuation:
        val_df, size_df = compute_valuation_size(target_date)
        if not val_df.empty:
            write_factor_file(val_df, target_date, "factors_financial.parquet")
        if not size_df.empty:
            write_factor_file(size_df, target_date, "factors_financial.parquet")


def main():
    all_dates = GOOD_DATES + JULY_DATES
    logger.info(
        "目标日期: %d dates (%s .. %s)", len(all_dates), all_dates[0], all_dates[-1]
    )

    for target_date in all_dates:
        render_date_for_date(target_date)

    logger.info("=" * 60)
    logger.info("完成!")


if __name__ == "__main__":
    main()
