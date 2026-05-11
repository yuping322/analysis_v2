"""FactorAPI → ML 训练数据格式适配器

将 FactorAPI 输出的因子数据转为远程 V2/V3 代码能消费的 CSV 格式。

输出路径: data_cache/ml_data/factors/{year}/factors_YYYYMMDD.csv
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.data import get_stock_daily
from analysis_v2.factors.api.core import FactorAPI

logger = logging.getLogger(__name__)


def export_factors_to_csv(
    symbols: list[str],
    factor_names: list[str],
    start_date: str,
    end_date: str,
    output_dir: str = "data_cache/ml_data/factors",
) -> list[str]:
    """从 FactorAPI 获取因子值，转换为 V3 代码能消费的 CSV 格式。

    Args:
        symbols: 股票代码列表（如 ["000001.SZ", "000002.SZ"]）
        factor_names: 因子名称列表
        start_date: 起始日期 YYYY-MM-DD
        end_date: 截止日期 YYYY-MM-DD
        output_dir: CSV 输出根目录

    Returns:
        生成的 CSV 文件路径列表
    """
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. 从 FactorAPI 获取因子值
    api = FactorAPI()
    factor_result = api.get_factors(
        securities=symbols,
        factors=factor_names,
        start_date=start_date,
        end_date=end_date,
    )

    # 转为 long format: [date, symbol, factor_name, value]
    df_long = factor_result.to_long()
    if df_long.empty:
        logger.warning("No factor data returned for %s ~ %s", start_date, end_date)
        return []

    # 2. 从数据源获取元数据 (close, volume, is_st, is_suspended)
    meta_data = []
    for symbol in symbols:
        df_price = get_stock_daily(symbol, start_date=start_date, end_date=end_date)
        if df_price is not None and not df_price.empty:
            df_price["instrument"] = symbol
            meta_data.append(df_price)

    if meta_data:
        meta_df = pd.concat(meta_data).reset_index()
    else:
        meta_df = pd.DataFrame()

    # 3. 从 long 格式 pivot 成 wide: (date, symbol) x factor
    factor_wide = df_long.pivot_table(
        index=["date", "symbol"],
        columns="factor",
        values="value",
    ).reset_index()

    # 4. 合并因子值和元数据
    factor_wide = factor_wide.rename(
        columns={"date": "trade_date", "symbol": "instrument"}
    )

    if not meta_df.empty:
        meta_cols = [
            "trade_date",
            "instrument",
            "close",
            "volume",
            "is_st",
            "is_suspended",
        ]
        available = [c for c in meta_cols if c in meta_df.columns]
        factor_wide = factor_wide.merge(
            meta_df[available], on=["trade_date", "instrument"], how="left"
        )
    else:
        for col in ["close", "volume", "is_st", "is_suspended"]:
            if col not in factor_wide.columns:
                factor_wide[col] = np.nan

    # 5. 计算 future_return_1d (T+1收益率) 和 label (截面rank标准化)
    factor_wide = factor_wide.sort_values(["instrument", "trade_date"]).reset_index(
        drop=True
    )

    if "close" in factor_wide.columns and factor_wide["close"].notna().any():
        factor_wide["future_return_1d"] = (
            factor_wide.groupby("instrument")["close"].pct_change().shift(-1)
        )
        # 截面 rank 标准化: [-0.5, +0.5]
        factor_wide["label"] = factor_wide.groupby("trade_date")[
            "future_return_1d"
        ].transform(lambda s: s.rank(pct=True) - 0.5)
    else:
        factor_wide["future_return_1d"] = np.nan
        factor_wide["label"] = np.nan

    # 6. 计算 risk_flag
    if "is_st" in factor_wide.columns and "is_suspended" in factor_wide.columns:
        factor_wide["risk_flag"] = factor_wide["is_st"].fillna(0).astype(
            int
        ) | factor_wide["is_suspended"].fillna(0).astype(int)
    else:
        factor_wide["risk_flag"] = 0

    # 7. 排序列顺序 (V3 期望格式)
    required_cols = [
        "trade_date",
        "instrument",
        "close",
        "volume",
        "is_suspended",
        "is_st",
        "risk_flag",
        "future_return_1d",
        "label",
    ]
    present_cols = [c for c in required_cols if c in factor_wide.columns]
    factor_cols = [c for c in factor_names if c in factor_wide.columns]
    out_cols = present_cols + factor_cols

    output = factor_wide[out_cols].copy()

    # 8. 按年/日期分目录保存 CSV
    output["trade_date"] = pd.to_datetime(output["trade_date"])
    output = output.sort_values(["trade_date", "instrument"])

    generated_files = []
    for date_val, group in output.groupby(output["trade_date"].dt.date):
        year = str(date_val.year)
        date_str = date_val.strftime("%Y%m%d")
        date_dir = output_root / year
        date_dir.mkdir(parents=True, exist_ok=True)
        file_path = date_dir / f"factors_{date_str}.csv"
        group.to_csv(file_path, index=False)
        generated_files.append(str(file_path))

    logger.info(
        "Exported %d files (%d rows) to %s",
        len(generated_files),
        len(output),
        output_root,
    )
    return generated_files
