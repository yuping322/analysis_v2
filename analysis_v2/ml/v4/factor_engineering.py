"""
Tushare Pro 因子工程 — 把原始数据转换为截面因子并合并到 ML pipeline

流程：
1. 加载 tushare_pro 下载的原始数据
2. 按交易日生成截面因子（rank 分）
3. 与现有 v3 日度因子文件对齐合并
4. 输出到 data_cache/temp/ml_v4/tushare_pro/factors/YYYY/factors_{date}.csv

用法::

    python -m analysis_v2.ml.v4.factor_engineering
    python -m analysis_v2.ml.v4.factor_engineering --start 20250201 --end 20260512
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
COMMERCIAL_DIR = BASE_DIR / "data_cache" / "temp" / "ml_v4" / "tushare_pro"
V3_FACTORS_DIR = BASE_DIR / "data_cache" / "ml_data" / "factors"


def _symbol_to_instrument(code: str) -> str:
    """000001.SZ → 000001.XSHE, 600000.SH → 600000.XSHG"""
    code = code.upper()
    return code.replace(".SH", ".XSHG").replace(".SZ", ".XSHE")


def _instrument_to_symbol(code: str) -> str:
    """000001.XSHE → 000001.SZ, 600000.XSHG → 600000.SH"""
    return code.replace(".XSHG", ".SH").replace(".XSHE", ".SZ")


# ═════════════════════════════════════════════════════════════════════════
#  因子工程
# ═════════════════════════════════════════════════════════════════════════


def load_daily_basic(trade_date: str) -> pd.DataFrame:
    """加载日频基础指标（PE、PB、换手率等）并计算截面因子。"""
    f = COMMERCIAL_DIR / "daily_basic.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    if "trade_date" not in df.columns:
        return pd.DataFrame()

    sub = df[df["trade_date"] == trade_date].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["instrument"] = sub["ts_code"].apply(_symbol_to_instrument)

    # PE、PB、PS、PCF — 越小越好 → rank 后反转
    for col in ["pe_ttm", "pb_lf", "ps_ttm", "pcf_ncf_ttm"]:
        if col not in sub.columns:
            continue
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        # 负值 PE/PB 设 NaN（亏损股）
        sub.loc[sub[col] <= 0, col] = float("nan")
        sub[f"{col}_inverse"] = 1 - sub[col].rank(pct=True, na_option="keep")

    # 换手率 rank（越高越好）
    for col in ["turnover_rate", "turnover_rate_f", "volume_ratio"]:
        if col not in sub.columns:
            continue
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub[f"{col}_rank"] = sub[col].rank(pct=True)

    # 市值 rank（越小越好，log 之后反转）
    for col in ["total_mv", "circ_mv"]:
        if col not in sub.columns:
            continue
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub[f"{col}_log_rank"] = sub[col].apply(lambda x: float("nan") if pd.isna(x) else x).rank(pct=True)

    # 因子列
    factor_cols = [c for c in sub.columns if any(suffix in c for suffix in ["_rank", "_inverse"])]
    out = sub[["instrument", "trade_date"] + factor_cols].copy()
    return out


def load_moneyflow(trade_date: str) -> pd.DataFrame:
    """加载资金流向因子。"""
    f = COMMERCIAL_DIR / "moneyflow.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    if "trade_date" not in df.columns:
        return pd.DataFrame()

    sub = df[df["trade_date"] == trade_date].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["instrument"] = sub["ts_code"].apply(_symbol_to_instrument)

    for col in ["buy_lg_amount", "buy_md_amount", "buy_sm_amount",
                "sell_lg_amount", "sell_md_amount", "sell_sm_amount"]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")

    # 主力净流入率（越高越好）
    if "buy_lg_amount" in sub.columns:
        sub["main_net"] = sub["buy_lg_amount"].fillna(0) + sub["buy_md_amount"].fillna(0) - \
                          sub["sell_lg_amount"].fillna(0) - sub["sell_md_amount"].fillna(0)
        sub["main_net_rank"] = sub["main_net"].rank(pct=True)

    # 小单净流入率（反向指标，越低越好）
    if "buy_sm_amount" in sub.columns:
        sub["small_net"] = sub["buy_sm_amount"].fillna(0) - sub["sell_sm_amount"].fillna(0)
        sub["small_net_rank"] = 1 - sub["small_net"].rank(pct=True)

    factor_cols = [c for c in sub.columns if "_rank" in c]
    out = sub[["instrument", "trade_date"] + factor_cols].copy()
    return out


def load_fina_indicator() -> pd.DataFrame:
    """加载财务指标（已对齐到每只股票的最新报告期）。"""
    f = COMMERCIAL_DIR / "fina_indicator.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    if df.empty or "ts_code" not in df.columns:
        return pd.DataFrame()

    df["instrument"] = df["ts_code"].apply(_symbol_to_instrument)

    # 只保留数值型因子列
    numeric_cols = []
    for col in df.columns:
        if col in ("ts_code", "ann_date", "end_date", "instrument"):
            continue
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            numeric_cols.append(col)
        except Exception:
            pass

    # rank 每个因子
    for col in numeric_cols:
        if df[col].notna().sum() > 50:
            df[f"fi_{col}_rank"] = df[col].rank(pct=True)

    rank_cols = [c for c in df.columns if c.startswith("fi_")]
    out = df[["instrument"] + rank_cols].copy()
    return out


def load_forecast() -> pd.DataFrame:
    """加载分析师盈利预测（已对齐到每只股票）。"""
    f = COMMERCIAL_DIR / "forecast.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    if df.empty or "ts_code" not in df.columns:
        return pd.DataFrame()

    df["instrument"] = df["ts_code"].apply(_symbol_to_instrument)

    numeric_cols = []
    for col in df.columns:
        if col in ("ts_code", "ann_date", "end_date", "type", "instrument"):
            continue
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            numeric_cols.append(col)
        except Exception:
            pass

    for col in numeric_cols:
        if df[col].notna().sum() > 10:
            df[f"fc_{col}_rank"] = df[col].rank(pct=True)

    rank_cols = [c for c in df.columns if c.startswith("fc_")]
    out = df[["instrument"] + rank_cols].copy()
    return out


# ═════════════════════════════════════════════════════════════════════════
#  合并到 v3 因子文件
# ═════════════════════════════════════════════════════════════════════════


def merge_into_v3(trade_date: str, output_dir: Path | None = None) -> pd.DataFrame | None:
    """加载 v3 因子文件 + 新增 Tushare 商业因子，合并输出。"""
    ym = trade_date[:4]
    v3_file = V3_FACTORS_DIR / ym / f"factors_{trade_date}.csv"
    if not v3_file.exists():
        return None

    v3_df = pd.read_csv(v3_file, nrows=0)  # 只读列
    v3_cols = set(v3_df.columns)

    # 收集商业因子
    parts = []

    # 1) 财务因子（跨日期不变，按 instrument merge）
    fi_df = load_fina_indicator()
    if not fi_df.empty:
        parts.append(fi_df)
        logger.debug("财务因子: %d 行", len(fi_df))

    fc_df = load_forecast()
    if not fc_df.empty:
        parts.append(fc_df)
        logger.debug("预测因子: %d 行", len(fc_df))

    # 2) 日频因子（按 trade_date filter）
    db_df = load_daily_basic(trade_date)
    if not db_df.empty:
        parts.append(db_df)
        logger.debug("daily_basic 因子: %d 行", len(db_df))

    mf_df = load_moneyflow(trade_date)
    if not mf_df.empty:
        parts.append(mf_df)
        logger.debug("moneyflow 因子: %d 行", len(mf_df))

    if not parts:
        return None

    # 合并商业因子到 v3
    result = v3_df.copy()  # 只有列名的空 df
    # 重新加载完整 v3 数据
    v3_full = pd.read_csv(v3_file, low_memory=False)

    for part in parts:
        result = result.merge(part, on="instrument", how="left")

    # 保存
    out_dir = output_dir or (COMMERCIAL_DIR / "factors" / ym)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"factors_{trade_date}.csv"
    result.to_csv(out_file, index=False)
    logger.info("合并因子 %s: %d 行 x %d 列 → %s", trade_date, len(result), len(result.columns), out_file)
    return result


# ═════════════════════════════════════════════════════════════════════════
#  主函数
# ═════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Tushare Pro 因子工程")
    parser.add_argument("--start", default="20250201")
    parser.add_argument("--end", default="20260512")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    from analysis_v2.ml.v4.data_download import _get_pro, get_trade_dates
    pro = _get_pro()
    trade_dates = get_trade_dates(args.start, args.end)

    logger.info("因子工程: %d 个交易日", len(trade_dates))
    done = 0
    for td in trade_dates:
        merge_into_v3(td)
        done += 1
        if done % 20 == 0:
            logger.info("进度: %d/%d", done, len(trade_dates))

    logger.info("因子工程完成!")


if __name__ == "__main__":
    main()
