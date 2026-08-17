"""市值分层分析 — 评估因子在不同市值区间的一致性。

将股票按市值分为三个区间：
- 小盘：< 100亿
- 中盘：100-300亿
- 大盘：> 300亿

用于检测因子收益是否来自市值暴露（避免选到纯市值效应因子）。

用法：
    from analysis_v2.evaluation.statistics.cap_stratification import analyze_cap_stratification

    results = analyze_cap_stratification(expr, panel_2026, close_wide)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR, FACTOR_CACHE_DIR, MARKET_DATA_DIR

logger = logging.getLogger(__name__)

COMMISSION = 0.0003


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------


def load_market_cap_from_cache(
    start_date: str = "2026-01-02",
    end_date: str = "2026-05-08",
) -> pd.DataFrame:
    """从因子缓存加载市值数据。

    Parameters
    ----------
    start_date : str
        开始日期
    end_date : str
        结束日期

    Returns
    -------
    pd.DataFrame
        包含 date, symbol, market_cap, circulating_market_cap 列
    """
    paths = []
    cache_dir = FACTOR_CACHE_DIR
    for year_dir in sorted(cache_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            d = date_dir.name
            if start_date <= d <= end_date:
                p = date_dir / "factors.parquet"
                if p.exists():
                    paths.append(str(p))

    if not paths:
        logger.warning("No factor files found for %s ~ %s", start_date, end_date)
        return pd.DataFrame()

    conn = duckdb.connect()
    df = conn.execute(
        f"SELECT date, symbol, market_cap, circulating_market_cap "
        f"FROM read_parquet({paths!r}, union_by_name=true) "
        f"WHERE market_cap IS NOT NULL AND market_cap > 0"
    ).fetchdf()
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    logger.info(
        "Loaded market_cap: %d rows, %d dates, %d symbols",
        len(df),
        df["date"].nunique(),
        df["symbol"].nunique(),
    )

    return df


# ---------------------------------------------------------------------------
# 市值分组阈值
# ---------------------------------------------------------------------------

CAP_THRESHOLDS = [
    ("< 100亿 (small)", lambda c: c < 1e10),
    ("100-300亿 (mid)", lambda c: (c >= 1e10) & (c < 3e10)),
    ("> 300亿 (large)", lambda c: c >= 3e10),
]


# ---------------------------------------------------------------------------
# 市值分层回测
# ---------------------------------------------------------------------------


def bt_cap_split(
    factor_s: pd.Series,
    cap_df: pd.DataFrame,
    close_wide: pd.DataFrame,
    direction: str = "long",
    nq: int = 5,
    comm: float = COMMISSION,
) -> list[dict[str, Any]]:
    """Run backtest split by ABSOLUTE market cap thresholds.

    Groups:
      small: < 100亿
      mid:   100-300亿
      large: > 300亿

    Parameters
    ----------
    factor_s : pd.Series
        因子值（MultiIndex: date, symbol）
    cap_df : pd.DataFrame
        市值数据（date, symbol, market_cap）
    close_wide : pd.DataFrame
        收盘价宽表（index=date, columns=symbol）
    direction : str
        "long" 或 "short"
    nq : int
        分位数数量（默认 5，即 top/bottom 20%）
    comm : float
        佣金费率

    Returns
    -------
    list[dict]
        每个市值分组的回测结果
    """
    fw = factor_s.unstack(level="symbol")
    fw.index = pd.DatetimeIndex(fw.index)

    cw = cap_df.pivot_table(index="date", columns="symbol", values="market_cap")
    cw.index = pd.DatetimeIndex(cw.index)

    common_dates = fw.index.intersection(close_wide.index)
    common_symbols = fw.columns.intersection(close_wide.columns)
    cap_symbols = cw.columns
    cap_dates = cw.index
    common_symbols = common_symbols.intersection(cap_symbols)
    common_dates = common_dates.intersection(cap_dates)

    fw = fw.loc[common_dates, common_symbols]
    cw = cw.loc[common_dates, common_symbols]
    ca = close_wide.loc[common_dates, common_symbols]

    if fw.empty:
        return []

    results = []
    for label, condition in CAP_THRESHOLDS:
        mask = condition(cw).astype(bool)
        n_stocks = mask.sum(axis=1)

        fw_masked = fw.where(mask, np.nan)
        if direction == "long":
            sig = (fw_masked.rank(axis=1, pct=True) >= 1 - 1 / nq).astype(float)
        else:
            sig = (fw_masked.rank(axis=1, pct=True) <= 1 / nq).astype(float)

        sig = sig.shift(1)
        sig.iloc[0] = 0

        ret = ca.pct_change().fillna(0).replace([np.inf, -np.inf], 0)
        pr = (ret * sig).sum(axis=1) / sig.sum(axis=1).clip(lower=1)
        chg = (sig.shift(1).fillna(0) != sig).sum(axis=1)
        prn = pr - (chg > 0).astype(float) * comm

        nav = (1 + prn).cumprod() * 1e6
        nav = nav.fillna(1e6)
        tr = (nav.iloc[-1] / 1e6 - 1) if len(nav) > 1 else 0
        ar = (1 + tr) ** (252 / max(len(nav), 1)) - 1
        mdd = ((nav - nav.cummax()) / nav.cummax()).min()
        dr = prn.dropna()
        sh = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 1e-10 else 0
        wr = (dr > 0).mean()
        n_trades = int(sig.sum().sum())

        results.append(
            {
                "group": label,
                "avg_n_stocks": float(n_stocks.mean()),
                "total_return": float(tr),
                "annual_return": float(ar),
                "sharpe_ratio": float(sh),
                "max_drawdown": float(mdd),
                "win_rate": float(wr),
                "n_days": len(nav),
                "n_trades": n_trades,
            }
        )

    return results


# ---------------------------------------------------------------------------
# 综合分析
# ---------------------------------------------------------------------------


def analyze_cap_stratification(
    expressions: list[str],
    panel: pd.DataFrame,
    close_wide: pd.DataFrame,
    cap_df: pd.DataFrame | None = None,
    start_date: str = "2026-01-02",
    end_date: str = "2026-05-08",
) -> list[dict[str, Any]]:
    """分析因子表达式在市值分层的表现。

    Parameters
    ----------
    expressions : list[str]
        因子表达式列表
    panel : pd.DataFrame
        因子面板（MultiIndex 或普通 DataFrame）
    close_wide : pd.DataFrame
        收盘价宽表
    cap_df : pd.DataFrame | None
        市值数据，如为 None 则自动从缓存加载
    start_date : str
        开始日期
    end_date : str
        结束日期

    Returns
    -------
    list[dict]
        每个表达式在每个市值分层的回测结果
    """

    if cap_df is None:
        cap_df = load_market_cap_from_cache(start_date, end_date)

    # ── local safe expression evaluator (inlined from deleted core/expr_eval.py) ──
    import ast

    import numpy as np
    import pandas as pd

    from analysis_v2.core.transform import (
        safe_boll,
        safe_delta,
        safe_ema,
        safe_inverse,
        safe_kurt,
        safe_log,
        safe_macd,
        safe_max,
        safe_min,
        safe_momentum,
        safe_negate,
        safe_rank,
        safe_roc,
        safe_rsi,
        safe_sign,
        safe_skew,
        safe_sma,
        safe_sqrt,
        safe_std,
        safe_zscore,
    )
    from analysis_v2.factors.expression.phase2_ops import (
        days_from_last_change,
        humpdecay,
        last_diff_value,
        normalize,
        pasteurize,
        ts_backfill,
        ts_ir,
        ts_kurtosis,
        ts_regression,
        ts_skewness,
    )

    _SAFE: dict[str, Any] = {
        "log": safe_log,
        "sqrt": safe_sqrt,
        "abs": np.abs,
        "rank": safe_rank,
        "zscore": safe_zscore,
        "sign": safe_sign,
        "neg": safe_negate,
        "inv": safe_inverse,
        "sma": safe_sma,
        "ema": safe_ema,
        "std": safe_std,
        "rsi": safe_rsi,
        "macd": safe_macd,
        "momentum": safe_momentum,
        "roc": safe_roc,
        "skew": safe_skew,
        "kurt": safe_kurt,
        "min": safe_min,
        "max": safe_max,
        "delta": safe_delta,
        "boll": safe_boll,
        "ts_skewness": ts_skewness,
        "ts_kurtosis": ts_kurtosis,
        "ts_ir": ts_ir,
        "ts_backfill": ts_backfill,
        "ts_regression": ts_regression,
        "normalize": normalize,
        "pasteurize": pasteurize,
        "days_from_last_change": days_from_last_change,
        "last_diff_value": last_diff_value,
        "humpdecay": humpdecay,
    }

    def _safe_eval(expr: str) -> pd.Series | None:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            return None
        safe: dict[str, Any] = {c: panel[c] for c in panel.columns}
        safe.update(_SAFE)
        safe.update({"np": np, "pd": pd})
        try:
            r = eval(expr, {"__builtins__": {}}, safe)
            if isinstance(r, pd.Series):
                return r.replace([np.inf, -np.inf], np.nan)
            if isinstance(r, (int, float, np.number)):
                return pd.Series(r, index=panel.index)
            return None
        except Exception:
            return None

    all_output = []

    for expr in expressions:
        fs = _safe_eval(expr)
        if fs is None or fs.dropna().empty:
            logger.warning("Skipping expression: %s", expr[:50])
            continue

        for direction in ["long", "short"]:
            results = bt_cap_split(fs, cap_df, close_wide, direction)
            if not results:
                continue

            for res in results:
                all_output.append(
                    {
                        "expression": expr,
                        "direction": direction,
                        **res,
                    }
                )

            # 分析小盘 vs 大盘
            groups_by_label = {r["group"]: r for r in results}
            small = groups_by_label.get("< 100亿 (small)")
            large = groups_by_label.get("> 300亿 (large)")

            if small and large and large["avg_n_stocks"] >= 5:
                if large["sharpe_ratio"] > 1.5:
                    ratio = small["sharpe_ratio"] / large["sharpe_ratio"]
                    if ratio > 2:
                        res_type = "small_cap_dominant"
                    elif ratio > 1.3:
                        res_type = "slight_small_cap"
                    else:
                        res_type = "cross_cap_robust"
                else:
                    res_type = "large_cap_failed"
            elif large and large["avg_n_stocks"] < 5:
                res_type = "insufficient_large_sample"
            else:
                res_type = "normal"

            # 添加分析结果
            for i, res in enumerate(results):
                all_output[-len(results) + i]["analysis"] = res_type

    return all_output


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="市值分层分析")
    parser.add_argument(
        "--input",
        default=str(CACHE_DIR / "temp" / "mining" / "oos_final_2026.json"),
        help="结果 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        default=str(CACHE_DIR / "temp" / "mining" / "oos_stratified_v3_2026.json"),
        help="输出 JSON 文件路径",
    )
    parser.add_argument(
        "--start",
        default="2026-01-02",
        help="开始日期",
    )
    parser.add_argument(
        "--end",
        default="2026-05-08",
        help="结束日期",
    )
    args = parser.parse_args()

    from analysis_v2.data.panel_loader import build_factor_panel

    # 构建面板
    panel_2026 = build_factor_panel(
        start_date=args.start,
        end_date=args.end,
        max_symbols=500,
        return_horizon=1,
        winsorize=True,
        standardize=True,
    )
    print(f"Panel shape: {panel_2026.shape}")

    # 加载市值
    cap_data = load_market_cap_from_cache(args.start, args.end)
    if cap_data.empty:
        print("[FATAL] No market_cap data loaded. Aborting.")
        return

    # 构建收盘价
    market_dir = MARKET_DATA_DIR / "daily" / "stock_daily"
    extra_end = "2026-05-20"
    paths = [
        str(p)
        for d in sorted(market_dir.iterdir())
        if d.is_dir() and "2026-01-02" <= d.name.replace("date=", "") <= extra_end
        for p in d.iterdir()
        if p.suffix == ".parquet"
    ]
    conn = duckdb.connect()
    close_df = conn.execute(
        "SELECT symbol, date, close FROM read_parquet(%s, union_by_name=true) "
        "WHERE close IS NOT NULL" % repr(paths)
    ).fetchdf()
    conn.close()
    close_df["date"] = pd.to_datetime(close_df["date"])
    close_df = close_df.drop_duplicates(subset=["symbol", "date"], keep="first")
    close_wide = close_df.pivot_table(index="date", columns="symbol", values="close")
    close_wide.index = pd.DatetimeIndex(close_wide.index).sort_values()
    print(f"Close wide: {close_wide.shape}")

    # 加载表达式
    results_file = Path(args.input)
    if results_file.exists():
        results_data = json.loads(results_file.read_text())
        expressions = list(
            dict.fromkeys(r["expression"] for r in results_data["results"])
        )
    else:
        print("[WARN] Input file not found, using default expressions")
        expressions = []

    # 分析
    all_output = analyze_cap_stratification(
        expressions, panel_2026, close_wide, cap_data, args.start, args.end
    )

    # 保存
    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(all_output, indent=2, ensure_ascii=False, default=str)
    )
    print(f"Results saved to {out_file}")
    print(f"Total: {len(all_output)} records")


if __name__ == "__main__":
    main()
