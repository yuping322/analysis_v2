"""方向4 — 数据质量深度诊断。

排查 cb_daily 中的异常：
1. amount=0 / vol=0 行的占比与时间分布
2. 大幅涨跌幅（>20%）的时间聚集性（是否集中在强赎日）
3. 时间序列缺口（节假日 / 退市前）
4. 复权一致性（close vs 上一日 close*pre_close）
5. 数据源稳定性：早期 vs 近期
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def diagnose_data_quality(daily: pd.DataFrame) -> dict:
    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 1. zero rows
    zero_amt = (daily["amount"] == 0).sum()
    zero_vol = (daily["vol"] == 0).sum()
    zero_close = (daily["close"] == 0).sum()

    # 2. large moves
    daily["ret"] = daily.groupby("ts_code")["close"].pct_change(fill_method=None)
    abs_ret = daily["ret"].abs()
    moves_10 = (abs_ret > 0.10).sum()
    moves_20 = (abs_ret > 0.20).sum()
    moves_50 = (abs_ret > 0.50).sum()

    # 3. 时间聚集
    daily["year"] = daily["trade_date"].dt.year
    moves_20_by_year = daily[abs_ret > 0.20].groupby("year").size().to_dict()
    moves_20_by_year = {int(k): int(v) for k, v in moves_20_by_year.items()}

    # 4. close 复权一致性
    daily["pre_close"] = pd.to_numeric(daily["pre_close"], errors="coerce")
    daily["expected_close"] = daily.groupby("ts_code")["pre_close"].shift(-1)
    daily["adj_diff"] = (daily["close"] - daily["expected_close"]).abs()
    adj_inconsistent = (daily["adj_diff"] > 0.01).sum()

    # 5. 时间序列缺口：每只券应该连续5个交易日
    daily_sorted = daily.sort_values(["ts_code", "trade_date"])
    daily_sorted["prev_date"] = daily_sorted.groupby("ts_code")["trade_date"].shift(1)
    daily_sorted["date_gap_days"] = (
        daily_sorted["trade_date"] - daily_sorted["prev_date"]
    ).dt.days
    gaps = daily_sorted[daily_sorted["date_gap_days"] > 10]  # >10日 即长假/停牌
    n_gaps = len(gaps)

    # 6. 早期 vs 近期覆盖率
    daily["month"] = daily["trade_date"].dt.to_period("M")
    bonds_per_month = daily.groupby("month")["ts_code"].nunique().to_dict()
    bonds_per_month = {str(k): int(v) for k, v in bonds_per_month.items()}

    # 7. 同券内 prev_close 与 close 一致
    daily["close_lag1"] = daily.groupby("ts_code")["close"].shift(1)
    daily["daily_change"] = (daily["close"] / daily["close_lag1"] - 1).abs()
    abnormal_change = daily[
        (daily["daily_change"].notna()) & (daily["daily_change"] > 0.20)
    ].shape[0]

    return {
        "total_rows": len(daily),
        "n_unique_bonds": int(daily["ts_code"].nunique()),
        "date_range": {
            "start": str(daily["trade_date"].min().date()),
            "end": str(daily["trade_date"].max().date()),
        },
        "zero_values": {
            "amount_zero_pct": float(zero_amt / len(daily) * 100),
            "vol_zero_pct": float(zero_vol / len(daily) * 100),
            "close_zero_pct": float(zero_close / len(daily) * 100),
        },
        "large_moves": {
            ">10pct": int(moves_10),
            ">20pct": int(moves_20),
            ">50pct": int(moves_50),
            "by_year": moves_20_by_year,
            "abnormal_change_rows": int(abnormal_change),
        },
        "consistency": {
            "adj_close_inconsistent": int(adj_inconsistent),
            "long_gaps_count": int(n_gaps),
        },
        "coverage_per_month": bonds_per_month,
        "verdict": "",
    }


def main() -> int:
    run = RunContext.create("research", "cb_data_quality")
    logger = setup_logging("cb_dataq", run.log_path)

    daily = _load_cached("convert_bond_daily")
    if daily is None:
        logger.error("no data")
        run.finish(1)
        return 1

    diag = diagnose_data_quality(daily)

    # 判定数据质量是否足以支撑研究
    n_bonds = diag["n_unique_bonds"]
    amt_zero = diag["zero_values"]["amount_zero_pct"]
    moves_20 = diag["large_moves"][">20pct"]
    coverage_min = min(diag["coverage_per_month"].values())
    coverage_max = max(diag["coverage_per_month"].values())

    if amt_zero < 5 and moves_20 > 100 and coverage_min >= 5:
        verdict = "GOOD - 数据质量足以支撑研究"
        kill_pass = True
    elif amt_zero < 20 and coverage_min >= 3:
        verdict = "ACCEPTABLE - 数据有噪声，需额外过滤"
        kill_pass = False
    else:
        verdict = "BAD - 数据质量不足，需换源"
        kill_pass = False
    diag["verdict"] = verdict

    payload = {
        "phase": "dir4_dataq",
        "kill_pass": kill_pass,
        "diagnostics": diag,
    }
    run.write_result_json(payload)

    md = [
        "# 方向4 — 数据质量诊断",
        "",
        f"## Verdict: {verdict}",
        "",
        f"- 总行数: {diag['total_rows']:,}",
        f"- 唯一券数: {n_bonds}",
        f"- 日期范围: {diag['date_range']['start']} ~ {diag['date_range']['end']}",
        "",
        "### 零值行",
        f"- amount=0: {diag['zero_values']['amount_zero_pct']:.2f}%",
        f"- vol=0: {diag['zero_values']['vol_zero_pct']:.2f}%",
        f"- close=0: {diag['zero_values']['close_zero_pct']:.2f}%",
        "",
        "### 极端涨跌幅",
        f"- >10%: {diag['large_moves']['>10pct']}",
        f"- >20%: {moves_20}",
        f"- >50%: {diag['large_moves']['>50pct']}",
        f"- 按年分布: {diag['large_moves']['by_year']}",
        "",
        "### 一致性",
        f"- 复权不一致行数: {diag['consistency']['adj_close_inconsistent']}",
        f"- >10 日缺口行数: {diag['consistency']['long_gaps_count']}",
        "",
        "### 每月覆盖率",
        f"- 最小: {coverage_min}",
        f"- 最大: {coverage_max}",
        f"- 中位: {sorted(diag['coverage_per_month'].values())[len(diag['coverage_per_month']) // 2]}",
        "",
    ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
