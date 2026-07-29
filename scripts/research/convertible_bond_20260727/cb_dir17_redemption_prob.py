"""方向 17 — 强赎概率模型 + 提前回避策略。

用 cb_share 的 acc_convert_ratio + stock 价格 proximity
预测强赎触发概率。高概率 → 回避（做空或剔除）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging, ROOT

CB_CACHE_DIR = ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def redemption_probability_model(
    daily: pd.DataFrame, share: pd.DataFrame, universe: pd.DataFrame,
    start: str, end: str,
) -> dict:
    """预测强赎触发概率 + 回避策略。"""
    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    daily_by_code = {c: df.set_index("trade_date").sort_index() for c, df in daily.groupby("ts_code")}

    share = share.copy()
    share["publish_date"] = pd.to_datetime(share.get("publish_date"), errors="coerce")
    share["acc_convert_ratio"] = pd.to_numeric(share["acc_convert_ratio"], errors="coerce")
    share["convert_price"] = pd.to_numeric(share["convert_price"], errors="coerce")

    universe = universe.copy()
    universe["maturity_date"] = pd.to_datetime(universe.get("maturity_date"), errors="coerce")
    universe["conv_price"] = pd.to_numeric(universe.get("conv_price"), errors="coerce")

    records = []
    for ts_code in daily_by_code:
        if ts_code not in universe["ts_code"].values:
            continue
        urow = universe[universe["ts_code"] == ts_code].iloc[0]
        conv_price = urow.get("conv_price")
        maturity = urow.get("maturity_date")
        if pd.isna(conv_price) or pd.isna(maturity):
            continue

        bond = daily_by_code[ts_code]
        if bond.empty:
            continue

        # 找该券的 share 历史
        bond_share = share[share["ts_code"] == ts_code].sort_values("publish_date")
        if bond_share.empty:
            continue

        for dt in bond.index:
            # 距到期天数
            days_to_mat = (maturity - dt).days
            if days_to_mat <= 0 or days_to_mat > 365:
                continue

            # 距下修触发价的距离 (使用 call_price 作为 proxy)
            call_price = urow.get("call_price") if "call_price" in urow.index else None
            if pd.isna(call_price):
                continue

            stock_row = bond.loc[[dt]]
            if stock_row.empty:
                continue
            cb_price = stock_row["close"].iloc[0]
            if pd.isna(cb_price) or cb_price <= 0:
                continue

            # 隐含正股价 = cb_price / (100/conv_price) = cb_price * conv_price / 100
            implied_stk = cb_price * conv_price / 100.0
            if implied_stk <= 0:
                continue

            # 距下修触发价比例 (call_price / implied_stk)
            # ratio < 1 → 正股已超 call_price → 可能被强赎
            # ratio > 1.3 → 远低于触发价 → 不会被强赎
            redemption_proximity = implied_stk / call_price if call_price > 0 else np.nan

            # 累计转股比例 (越高越接近强赎)
            latest_ratio = bond_share[bond_share["publish_date"] <= dt]["acc_convert_ratio"].dropna()
            acc_ratio = float(latest_ratio.iloc[-1]) if not latest_ratio.empty else np.nan

            # 距到期 < 6 个月 + 累计转股 > 50% → 高强赎概率
            high_prob = (days_to_mat < 180) and (pd.notna(acc_ratio) and acc_ratio > 0.5)

            # 距到期 < 3 个月 + 累计转股 > 30% → 极高强赎概率
            very_high_prob = (days_to_mat < 90) and (pd.notna(acc_ratio) and acc_ratio > 0.3)

            records.append({
                "ts_code": ts_code,
                "trade_date": dt.strftime("%Y-%m-%d"),
                "days_to_maturity": int(days_to_mat),
                "cb_price": float(cb_price),
                "implied_stk_price": float(implied_stk),
                "redemption_proximity": float(redemption_proximity) if pd.notna(redemption_proximity) else np.nan,
                "acc_convert_ratio": float(acc_ratio) if pd.notna(acc_ratio) else np.nan,
                "high_prob": bool(high_prob),
                "very_high_prob": bool(very_high_prob),
            })

    if not records:
        return {"error": "no records"}

    df = pd.DataFrame(records)

    # 回避策略：非常高的强赎概率 → 剔除该券
    # 看剔除后组合的表现
    very_high = df[df["very_high_prob"] == True]
    n_very_high = len(very_high)

    # 高概率券的 cb 收益 vs 整体
    high_prob_dates = set(very_high["trade_date"].unique()) if not very_high.empty else set()
    high_prob_rets = []
    all_rets = []
    for _, row in very_high.iterrows():
        dt = row["trade_date"]
        ts = row["ts_code"]
        if ts in daily_by_code:
            bond = daily_by_code[ts]
            idx = bond.index.get_loc(pd.Timestamp(dt))
            if idx < len(bond) - 1:
                ret = bond["close"].iloc[idx + 1] / bond["close"].iloc[idx] - 1
                high_prob_rets.append(ret)

    return {
        "n_records": len(df),
        "n_bonds": int(df["ts_code"].nunique()),
        "n_very_high_prob": n_very_high,
        "n_high_prob": int(df["high_prob"].sum()),
        "high_prob_rets": {
            "n": len(high_prob_rets),
            "avg_ret": float(np.mean(high_prob_rets)) if high_prob_rets else 0,
            "hit_rate": float((np.array(high_prob_rets) > 0).mean()) if high_prob_rets else 0,
        },
        "redemption_proximity_stats": {
            "mean": float(df["redemption_proximity"].mean()) if df["redemption_proximity"].notna().any() else 0,
            "median": float(df["redemption_proximity"].median()) if df["redemption_proximity"].notna().any() else 0,
        },
        "acc_ratio_stats": {
            "mean": float(df["acc_convert_ratio"].mean()) if df["acc_convert_ratio"].notna().any() else 0,
            "median": float(df["acc_convert_ratio"].median()) if df["acc_convert_ratio"].notna().any() else 0,
        },
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir17_redemption_prob")
    logger = setup_logging("cb_redprob", run.log_path)
    logger.info("方向17: 强赎概率模型")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    share = _load_cached("convert_bond_share")
    universe = _load_cached("convert_bond_universe")

    if daily is None or share is None or universe is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    stats = redemption_probability_model(daily, share, universe, start, end)

    kill_pass = False
    if "high_prob_rets" in stats and stats["high_prob_rets"]["n"] > 10:
        # 高概率被强赎的券 → 收益应为负 (回避策略有效)
        # 回避 = 不持有高概率券 → alpha 来源
        kill_pass = stats["high_prob_rets"]["avg_ret"] < -0.005

    payload = {
        "phase": "dir17_redemption_prob",
        "kill_pass": kill_pass,
        "stats": stats,
    }
    run.write_result_json(payload)

    md = [
        "# 方向17 — 强赎概率模型",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        f"- 记录数: {stats.get('n_records', 0)}",
        f"- 唯一券数: {stats.get('n_bonds', 0)}",
        f"- 极高强赎概率: {stats.get('n_very_high_prob', 0)}",
        f"- 高强赎概率: {stats.get('n_high_prob', 0)}",
    ]
    if "high_prob_rets" in stats:
        hr = stats["high_prob_rets"]
        md += [f"- 高概率券次日收益: avg={hr['avg_ret']:.4f}, hit_rate={hr['hit_rate']:.1%}"]
    if "redemption_proximity_stats" in stats:
        rp = stats["redemption_proximity_stats"]
        md += [f"- 强赎接近度: mean={rp['mean']:.3f}, median={rp['median']:.3f}"]
    if "acc_ratio_stats" in stats:
        ar = stats["acc_ratio_stats"]
        md += [f"- 累计转股比例: mean={ar['mean']:.3f}, median={ar['median']:.3f}"]

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())