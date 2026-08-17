"""方向3 — 下修博弈：conv_price 下调后入场。

逻辑：管理层主动下修转股价 → 强烈托盘信号 → 转股价值跃升。
cb_share 表每个 ts_code 有多行（不同时点的 convert_price）。
convert_price_initial → 多次下修记录。

策略：找出每只券 convert_price 历史最低点的日期（最深度下修）→ 做多后续 20 日。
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


def analyze_down_revision(
    daily: pd.DataFrame, share: pd.DataFrame, hold_days: int = 20
) -> dict:
    """每只券的 convert_price 下调历史 + 下调后涨跌幅。"""
    share = share.copy()
    share["publish_date"] = pd.to_datetime(share.get("publish_date"), errors="coerce")
    share["convert_price"] = pd.to_numeric(share["convert_price"], errors="coerce")
    share = share[share["publish_date"].notna() & share["convert_price"].notna()]
    share = share.sort_values(["ts_code", "publish_date"])

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 对每只券找 "首次 conv_price 下调" 日期
    down_dates: dict[str, pd.Timestamp] = {}
    for ts_code, grp in share.groupby("ts_code"):
        prices = grp["convert_price"].values
        dates = grp["publish_date"].values
        if len(prices) < 2:
            continue
        # 找首次下降（连续比前一行小）
        for i in range(1, len(prices)):
            if prices[i] < prices[i - 1]:
                down_dates[ts_code] = pd.Timestamp(dates[i])
                break

    if not down_dates:
        return {"error": "no down-revision events found"}

    records = []
    for ts_code, down_dt in down_dates.items():
        bond = (
            daily[daily["ts_code"] == ts_code]
            .sort_values("trade_date")
            .set_index("trade_date")
        )
        if bond.empty:
            continue
        pre_mask = (bond.index >= down_dt - pd.Timedelta(days=hold_days)) & (
            bond.index < down_dt
        )
        post_mask = (bond.index >= down_dt) & (
            bond.index <= down_dt + pd.Timedelta(days=hold_days)
        )
        pre = bond.loc[pre_mask, "close"].dropna()
        post = bond.loc[post_mask, "close"].dropna()
        if len(pre) < 2 or len(post) < 2:
            continue
        records.append(
            {
                "ts_code": ts_code,
                "down_date": down_dt.strftime("%Y-%m-%d"),
                "pre_ret": float(pre.iloc[-1] / pre.iloc[0] - 1),
                "post_ret": float(post.iloc[-1] / post.iloc[0] - 1),
            }
        )

    if not records:
        return {"error": "no valid down events with price data"}

    df = pd.DataFrame(records)
    return {
        "n_down_events": len(df),
        "n_unique_bonds": int(df["ts_code"].nunique()),
        "avg_pre_ret": float(df["pre_ret"].mean()),
        "avg_post_ret": float(df["post_ret"].mean()),
        "hit_rate": float((df["post_ret"] > 0).mean()),
        "median_post_ret": float(df["post_ret"].median()),
        "post_ret_p25": float(df["post_ret"].quantile(0.25)),
        "post_ret_p75": float(df["post_ret"].quantile(0.75)),
        "events": df.head(20).to_dict("records"),
    }


def main() -> int:
    run = RunContext.create("research", "cb_down_revision")
    logger = setup_logging("cb_downrev", run.log_path)
    logger.info("方向3: 下修博弈")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    share = _load_cached("convert_bond_share")

    if daily is None or daily.empty or share is None or share.empty:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    stats = analyze_down_revision(daily, share, hold_days=20)

    kill_pass = False
    if "hit_rate" in stats and "avg_post_ret" in stats:
        kill_pass = stats["hit_rate"] > 0.55 and stats["avg_post_ret"] > 0.02

    payload = {
        "phase": "dir3_downrev",
        "kill_pass": kill_pass,
        "stats": stats,
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    md = [
        "# 方向3 — 下修博弈",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
    ]
    if "error" in stats:
        md.append(f"**错误**: {stats['error']}")
    else:
        md += [
            f"- 下修事件数: {stats.get('n_down_events', 0)}",
            f"- 涉及券数: {stats.get('n_unique_bonds', 0)}",
            f"- 调价前 20 日均价: {stats.get('avg_pre_ret', 0):.4f}",
            f"- 调价后 20 日均价: {stats.get('avg_post_ret', 0):.4f}",
            f"- 命中率 (post>0): {stats.get('hit_rate', 0):.1%}",
            f"- 中位数: {stats.get('median_post_ret', 0):.4f}",
            "",
            "### 事件样本",
        ]
        for e in stats.get("events", [])[:10]:
            md.append(
                f"- {e['down_date']} {e['ts_code']}: pre={e['pre_ret']:.4f} post={e['post_ret']:.4f}"
            )

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
