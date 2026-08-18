"""方向10 — 临到期 YTM 套利。

逻辑：maturity_date < 6 个月且 YTM > 5% 的转债，
价格接近面值（100）但有较高剩余利息 → 持有到期收益可观。
策略：到期日 < 6 月 + YTM > 5% 阈值 → 做多。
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


def compute_ytm_proxy(
    close: float, conv_price: float, maturity_years: float, coupon_rate: float = 0.005
) -> float:
    """简化 YTM 计算（假设面值 100，债券平价）。

    YTM ≈ (100/close - 1) / maturity_years + coupon_rate
    """
    if close <= 0 or maturity_years <= 0:
        return 0.0
    return (100.0 / close - 1.0) / maturity_years + coupon_rate


def analyze_ytm_carry(
    daily: pd.DataFrame,
    universe: pd.DataFrame,
    start: str,
    end: str,
    ytm_threshold: float = 0.05,
    maturity_months: int = 6,
) -> dict:
    """临到期 + 高 YTM 券的持有到期收益。"""
    universe = universe.copy()
    universe["maturity_date"] = pd.to_datetime(
        universe.get("maturity_date"), errors="coerce"
    )
    universe["conv_price"] = pd.to_numeric(universe.get("conv_price"), errors="coerce")
    universe["coupon_rate"] = pd.to_numeric(
        universe.get("coupon_rate"), errors="coerce"
    ).fillna(0.5)
    universe = universe[
        universe["maturity_date"].notna() & universe["conv_price"].notna()
    ]

    if universe.empty:
        return {"error": "no universe data"}

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    records = []
    cutoff = pd.Timestamp(end)
    for _, row in universe.iterrows():
        ts_code = row.get("ts_code", "")
        maturity = row["maturity_date"]
        conv_price = row["conv_price"]
        coupon_rate = row["coupon_rate"] / 100.0  # 转 % 为小数

        # 只看窗口内会到期或临到期的券
        if maturity < pd.Timestamp(start) or maturity > cutoff:
            continue

        bond = daily[daily["ts_code"] == ts_code].sort_values("trade_date")
        if bond.empty:
            continue

        bond = bond.set_index("trade_date")
        # 选窗口内最后 100 个交易日作为入场点
        entry_window = bond[bond.index < maturity].tail(100)
        if entry_window.empty:
            continue

        # 计算每个入场日的 YTM
        for entry_date in entry_window.index:
            years_to_maturity = (maturity - entry_date).days / 365.0
            if years_to_maturity > maturity_months / 12.0:
                continue  # 还不够临到期

            entry_price = entry_window.loc[entry_date, "close"]
            if entry_price <= 50 or entry_price > 150:
                continue

            ytm = compute_ytm_proxy(
                entry_price, conv_price, years_to_maturity, coupon_rate
            )
            if ytm < ytm_threshold:
                continue

            # 到期日价格（面值 + 应付利息，简化按 100 计算）
            exit_price = 100.0
            ret = exit_price / entry_price - 1

            records.append(
                {
                    "ts_code": ts_code,
                    "entry_date": str(entry_date.date()),
                    "maturity": str(maturity.date()),
                    "entry_price": float(entry_price),
                    "ytm_at_entry": float(ytm),
                    "years_to_maturity": float(years_to_maturity),
                    "carry_ret": float(ret),
                }
            )

    if not records:
        return {"error": "no YTM signals"}

    df = pd.DataFrame(records)
    return {
        "n_signals": len(df),
        "n_unique_bonds": int(df["ts_code"].nunique()),
        "avg_ytm": float(df["ytm_at_entry"].mean()),
        "avg_carry_ret": float(df["carry_ret"].mean()),
        "median_carry_ret": float(df["carry_ret"].median()),
        "p25": float(df["carry_ret"].quantile(0.25)),
        "p75": float(df["carry_ret"].quantile(0.75)),
        "hit_rate": float((df["carry_ret"] > 0).mean()),
        "samples": df.head(20).to_dict("records"),
    }


def main() -> int:
    run = RunContext.create("research", "cb_ytm_carry")
    logger = setup_logging("cb_ytm", run.log_path)
    logger.info("方向10: 临到期 YTM 套利")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    universe = _load_cached("convert_bond_universe")

    if daily is None or universe is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    stats = analyze_ytm_carry(
        daily, universe, start, end, ytm_threshold=0.03, maturity_months=12
    )

    kill_pass = False
    if "hit_rate" in stats and "avg_carry_ret" in stats:
        kill_pass = stats["hit_rate"] > 0.7 and stats["avg_carry_ret"] > 0.01

    payload = {
        "phase": "dir10_ytm_carry",
        "kill_pass": kill_pass,
        "stats": stats,
    }
    run.write_result_json(payload)

    md = [
        "# 方向10 — 临到期 YTM 套利",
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
            f"- 平均入场 YTM: {stats['avg_ytm']:.4f}",
            f"- 平均到期收益: {stats['avg_carry_ret']:.4f}",
            f"- 中位到期收益: {stats['median_carry_ret']:.4f}",
            f"- 命中率: {stats['hit_rate']:.1%}",
            f"- p25: {stats['p25']:.4f}",
            f"- p75: {stats['p75']:.4f}",
            "",
            "### 信号样本",
        ]
        for e in stats.get("samples", [])[:10]:
            md.append(
                f"- {e['entry_date']} {e['ts_code']}: "
                f"价格={e['entry_price']:.1f}, YTM={e['ytm_at_entry']:.4f}, "
                f"到期收益={e['carry_ret']:.4f}"
            )

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
