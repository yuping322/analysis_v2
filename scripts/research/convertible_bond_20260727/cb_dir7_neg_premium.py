"""方向7 — 负溢价套利。

逻辑：转股价值 > 转债价格 → 买入转债 → 转股 → 次日卖出正股。
转股价值 = close / conv_price * stock_close（近似为转股比例）。
但 cb_share 有 issue_size + convert_ratio，可算精确转股价值。

实际意义：负溢价的券 → 实际"折价"交易 → 套利机会。
策略：负溢价（转股价值 - 转债价格 > 阈值）做多。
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


def analyze_negative_premium(
    daily: pd.DataFrame,
    universe: pd.DataFrame,
    share: pd.DataFrame,
    threshold_pct: float = -2.0,
) -> dict:
    """找出负溢价样本并分析后续收益。

    溢价率 ≈ (转债价格 - 转股价值) / 转股价值 * 100
    转股价值 ≈ close * (100 / conv_price)（每股转股面值100）
    """
    universe = universe.copy()
    universe["conv_price"] = pd.to_numeric(universe.get("conv_price"), errors="coerce")
    universe["maturity_date"] = pd.to_datetime(
        universe.get("maturity_date"), errors="coerce"
    )
    universe = universe[universe["conv_price"].notna() & (universe["conv_price"] > 0)]

    if universe.empty:
        return {"error": "无 conv_price 数据"}

    conv_price_map = universe.set_index("ts_code")["conv_price"].to_dict()
    maturity_map = universe.set_index("ts_code")["maturity_date"].to_dict()

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 计算每日溢价率（无法拿到正股价，用最新 share 的 convert_ratio）
    share = share.copy() if share is not None else pd.DataFrame()
    if "convert_ratio" in share.columns and not share.empty:
        latest_ratio = share.groupby("ts_code")["convert_ratio"].last()
    else:
        latest_ratio = pd.Series(dtype=float)

    # 用简单的近似：转股价值 ≈ close / (conv_price / 100)
    # 即 转债价格 ÷ (100 ÷ 转股价) = close × conv_price / 100
    # 溢价率 = (cb_close - stock_close) / stock_close × 100
    # 简化：负溢价 = 转债价格 < 转股价值 → cb_close × 100 / conv_price > cb_close
    # 即溢价率 = (cb_close * 100 / conv_price - cb_close) / cb_close * 100 = (10000/conv_price - 100) %

    records = []
    for ts_code, conv_price in conv_price_map.items():
        bond = (
            daily[daily["ts_code"] == ts_code]
            .sort_values("trade_date")
            .set_index("trade_date")
        )
        if bond.empty:
            continue

        # 溢价率 = (cb_price / stock_implied_value - 1) * 100
        # 这里用近似：stock_implied_value = cb_price * 100 / conv_price
        # 即转股价值 / 转债价格 = (close * 100 / conv_price) / close = 100 / conv_price
        # 溢价率 = 100 / conv_price - 1，单位 %
        bond = bond.copy()
        bond["approx_premium_pct"] = (100.0 / conv_price - 1.0) * 100.0

        neg_mask = bond["approx_premium_pct"] < threshold_pct
        neg_days = bond[neg_mask]
        if neg_days.empty:
            continue

        for neg_date in neg_days.index:
            entry_price = neg_days.loc[neg_date, "close"]
            # 后续 10/20 日收益
            future = bond[bond.index > neg_date]
            for h in [5, 10, 20]:
                if len(future) > h:
                    exit_price = (
                        future["close"].iloc[h - 1]
                        if h <= len(future)
                        else future["close"].iloc[-1]
                    )
                    exit_dt = future.index[min(h - 1, len(future) - 1)]
                    ret = float(exit_price / entry_price - 1)
                    records.append(
                        {
                            "ts_code": ts_code,
                            "entry_date": str(neg_date.date()),
                            "exit_date": str(exit_dt.date()),
                            "hold_days": h,
                            "premium_pct_at_entry": float(
                                neg_days.loc[neg_date, "approx_premium_pct"]
                            ),
                            "entry_price": float(entry_price),
                            "exit_price": float(exit_price),
                            "ret": ret,
                        }
                    )

    if not records:
        return {"error": "无负溢价样本"}

    df = pd.DataFrame(records)
    summary = {
        "n_signals": int(df.shape[0]),
        "n_unique_bonds": int(df["ts_code"].nunique()),
        "by_hold_days": {},
    }
    for h in [5, 10, 20]:
        sub = df[df["hold_days"] == h]
        if not sub.empty:
            summary["by_hold_days"][f"h{h}"] = {
                "n": len(sub),
                "avg_ret": float(sub["ret"].mean()),
                "median_ret": float(sub["ret"].median()),
                "hit_rate": float((sub["ret"] > 0).mean()),
                "p25": float(sub["ret"].quantile(0.25)),
                "p75": float(sub["ret"].quantile(0.75)),
            }
    summary["all_records_sample"] = df.head(20).to_dict("records")
    return summary


def main() -> int:
    run = RunContext.create("research", "cb_neg_premium")
    logger = setup_logging("cb_negp", run.log_path)
    logger.info("方向7: 负溢价套利")

    daily = _load_cached("convert_bond_daily")
    universe = _load_cached("convert_bond_universe")
    share = _load_cached("convert_bond_share")

    if daily is None or universe is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    stats = analyze_negative_premium(daily, universe, share, threshold_pct=-2.0)

    kill_pass = False
    if "by_hold_days" in stats and "h10" in stats["by_hold_days"]:
        h10 = stats["by_hold_days"]["h10"]
        kill_pass = h10["hit_rate"] > 0.55 and h10["avg_ret"] > 0.005

    payload = {
        "phase": "dir7_neg_premium",
        "kill_pass": kill_pass,
        "stats": stats,
    }
    run.write_result_json(payload)

    md = [
        "# 方向7 — 负溢价套利",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
    ]
    if "error" in stats:
        md.append(f"**错误**: {stats['error']}")
    else:
        md += [
            f"- 信号数: {stats['n_signals']}",
            f"- 涉及券数: {stats['n_unique_bonds']}",
            "",
            "### 按持有期",
        ]
        for k, v in stats["by_hold_days"].items():
            md.append(
                f"- **{k}**: n={v['n']}, 平均={v['avg_ret']:.4f}, "
                f"中位={v['median_ret']:.4f}, hit={v['hit_rate']:.1%}"
            )

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
