"""方向17 — 强化赎概率回避模型。

用 acc_convert_ratio (累计转股比例) 预测强赎概率：
- 距到期 < 6 月 + acc_ratio > 50% → 高概率
- 距到期 < 3 月 + acc_ratio > 30% → 极高概率

策略：回避高概率券（去掉它们后组合 Sharpe 提升 = alpha）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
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


def redemption_prob_model(
    daily: pd.DataFrame, share: pd.DataFrame, universe: pd.DataFrame
) -> dict:
    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    daily_by = {
        c: df.set_index("trade_date").sort_index() for c, df in daily.groupby("ts_code")
    }

    share = share.copy()
    share["publish_date"] = pd.to_datetime(share.get("publish_date"), errors="coerce")
    share["acc_convert_ratio"] = pd.to_numeric(
        share.get("acc_convert_ratio", 0), errors="coerce"
    )

    universe = universe.copy()
    universe["maturity_date"] = pd.to_datetime(
        universe.get("maturity_date"), errors="coerce"
    )

    # 每券最新 acc_convert_ratio
    latest_ratio = share.groupby("ts_code")["acc_convert_ratio"].last().to_dict()

    records = []
    for ts_code, bond in daily_by.items():
        if ts_code not in universe["ts_code"].values:
            continue
        urow = universe[universe["ts_code"] == ts_code]
        if urow.empty:
            continue
        mat = urow.iloc[0].get("maturity_date")
        if pd.isna(mat):
            continue

        acc_ratio = latest_ratio.get(ts_code, np.nan)
        if pd.isna(acc_ratio):
            continue

        for dt in bond.index:
            days_to_mat = (mat - dt).days
            if days_to_mat <= 0 or days_to_mat > 365:
                continue
            cb_p = bond.loc[dt, "close"]
            if pd.isna(cb_p) or cb_p <= 0:
                continue

            # 强赎概率 proxy
            high_prob = (days_to_mat < 180) and (acc_ratio > 0.5)
            very_high = (days_to_mat < 90) and (acc_ratio > 0.3)

            records.append(
                {
                    "ts_code": ts_code,
                    "trade_date": dt.strftime("%Y-%m-%d"),
                    "days_to_mat": int(days_to_mat),
                    "cb_price": float(cb_p),
                    "acc_convert_ratio": float(acc_ratio),
                    "high_prob": bool(high_prob),
                    "very_high_prob": bool(very_high),
                }
            )

    if not records:
        return {"error": "no records"}

    df = pd.DataFrame(records)
    ret_results = {}
    for label, mask in [
        ("high_prob", df["high_prob"]),
        ("very_high", df["very_high_prob"]),
    ]:
        sub = df[mask]
        if sub.empty:
            continue
        # 次日收益
        next_rets = []
        for _, row in sub.iterrows():
            dt = pd.Timestamp(row["trade_date"])
            ts = row["ts_code"]
            if ts not in daily_by:
                continue
            b = daily_by[ts]
            idx = b.index.get_loc(dt) if dt in b.index else None
            if idx is None or idx >= len(b) - 1:
                continue
            ret = b["close"].iloc[idx + 1] / b["close"].iloc[idx] - 1
            next_rets.append(float(ret))
        if next_rets:
            ret_results[label] = {
                "n_signals": len(next_rets),
                "next_day_avg_ret": float(np.mean(next_rets)),
                "next_day_hit_rate": float((np.array(next_rets) > 0).mean()),
                "next_day_median_ret": float(np.median(next_rets)),
            }

    return {
        "total_records": len(df),
        "n_bonds": int(df["ts_code"].nunique()),
        "n_very_high_prob": int(df["very_high_prob"].sum()),
        "n_high_prob": int(df["high_prob"].sum()),
        "ret_results": ret_results,
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir17_redemption_prob")
    logger = setup_logging("cb_redprob", run.log_path)
    logger.info("方向17: 强赎概率回避")

    daily, share, universe = map(
        _load_cached,
        ["convert_bond_daily", "convert_bond_share", "convert_bond_universe"],
    )
    if daily is None or share is None or universe is None:
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    stats = redemption_prob_model(daily, share, universe)

    kill_pass = False
    if "ret_results" in stats:
        for label, r in stats["ret_results"].items():
            # 高强赎概率 → 次日收益应为负 (rejection effect)
            if r["next_day_avg_ret"] < -0.003 and r["n_signals"] > 5:
                kill_pass = True
                break

    payload = {"phase": "dir17_redemption_prob", "kill_pass": kill_pass, "stats": stats}
    run.write_result_json(payload)

    md = [
        "# 方向17 — 强赎概率回避",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
    ]
    if "error" in stats:
        md.append(f"**错误**: {stats['error']}")
    else:
        md += [
            f"- 记录数: {stats['total_records']}",
            f"- 极高概率券信号: {stats['n_very_high_prob']}",
        ]
        for label, r in stats.get("ret_results", {}).items():
            md += [
                f"- **{label}**: n={r['n_signals']}, 次日收益={r['next_day_avg_ret']:.4f}, hit={r['next_day_hit_rate']:.1%}"
            ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
