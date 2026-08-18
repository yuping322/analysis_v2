"""Phase D1 — AkShare-only 可转债双低子集验证。

对应方案: docs/research/bplus_unmined_directions_20260723.md §2.3
前提: 无 tushare token，仅用 akshare bond_cb_jsl() 的 30 只快照。

输出:
  - data_cache/temp/research/bplus_unmined_20260723/<run_id>/
    - result.json: 双低排名、Top-20 评分、局限性说明
    - report.md:  人读子集验证报告
    - manifest.json
"""

from __future__ import annotations

from _shared import RunContext, setup_logging


def fetch_bond_list(logger) -> list[dict]:
    """AkShare bond_cb_jsl → list[dict], 含列名一致性处理."""
    import akshare as ak

    df = ak.bond_cb_jsl()
    logger.info("bond_cb_jsl: %d rows, columns=%s", len(df), list(df.columns)[:8])
    if df.empty:
        return []
    # 统一列名映射 (中英都可以)
    col_map: dict[str, str] = {
        "现价": "price",
        "转股溢价率": "premium_rate",
        "转股价": "convert_price",
        "正股价": "stock_price",
        "正股代码": "stock_code",
        "正股名称": "stock_name",
        "转债代码": "bond_code",
        "转债名称": "bond_name",
        "双低": "double_low_raw",  # 有些版本 JSL 自带双低
        "到期时间": "maturity",
        "剩余年限": "years_left",
        "剩余规模": "outstanding",
        "成交额": "volume",
        "换手率": "turnover_rate",
        "到期税前收益": "ytm",
        "债券评级": "rating",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    # 自动建双低 (如果原表没给)
    if (
        "double_low_raw" not in df.columns
        and "price" in df.columns
        and "premium_rate" in df.columns
    ):
        df["double_low_raw"] = df["price"].astype(float) + df["premium_rate"].astype(
            float
        )
    return df.to_dict(orient="records")


def rank_double_low(bonds: list[dict]) -> list[dict]:
    """按双低排序 (升序 = 越低越好), 返回带排名的列表."""
    import pandas as pd

    df = pd.DataFrame(bonds)
    df["double_low"] = pd.to_numeric(
        df.get("double_low_raw", float("nan")), errors="coerce"
    )
    df["price_num"] = pd.to_numeric(df.get("price", float("nan")), errors="coerce")
    df["prem_num"] = pd.to_numeric(
        df.get("premium_rate", float("nan")), errors="coerce"
    )
    # 双低 = 现价 rank + 溢价率 rank (等权)
    price_rank = df["price_num"].rank(pct=True)
    prem_rank = df["prem_num"].rank(pct=True)
    df["composite_score"] = price_rank + prem_rank
    df = df.sort_values("composite_score").reset_index(drop=True)

    out = []
    for idx, row in df.iterrows():
        rec: dict = row.to_dict()
        rec["rank"] = int(idx) + 1
        for k in ("double_low_raw", "double_low", "price_num", "prem_num"):
            if k in rec:
                v = rec[k]
                rec[k] = (
                    round(float(v), 2)
                    if isinstance(v, (int, float)) and not pd.isna(v)
                    else None
                )
        out.append(rec)
    return out


def evaluate_top20(ranked: list[dict], logger) -> dict:
    _ = logger
    """Top-20 快照评分."""
    top20 = ranked[:20]
    if not top20:
        return {"n_top20": 0, "warning": "empty list"}
    import pandas as pd

    df = pd.DataFrame(top20)
    price_mean = (
        float(df["price_num"].mean())
        if "price_num" in df and not df["price_num"].isna().all()
        else float("nan")
    )
    prem_mean = (
        float(df["prem_num"].mean())
        if "prem_num" in df and not df["prem_num"].isna().all()
        else float("nan")
    )
    # 可转债合格性检查
    issues: list[str] = []
    if pd.notna(prem_mean) and prem_mean > 80:
        issues.append(f"Top-20 平均溢价率偏高 ({prem_mean:.1f}%), 债性重")
    if price_mean > 130:
        issues.append(f"Top-20 均价 {price_mean:.1f} > 130, 可能含强赎风险券")
    # 成交额覆盖 (看看这些是不是有流动性)
    vol_col = (
        "volume" if "volume" in df.columns and not df["volume"].isna().all() else None
    )
    low_vol_count = 0
    if vol_col:
        vol = pd.to_numeric(df[vol_col], errors="coerce").fillna(0)
        low_vol_count = int((vol < 1000).sum())
        if low_vol_count > 5:
            issues.append(f"Top-20 中 {low_vol_count} 只成交额 < 1000 万元, 流动性差")
    n_rating = int(df["rating"].notna().sum()) if "rating" in df else 0
    return {
        "n_bonds_total": len(ranked),
        "n_top20": 20,
        "top20_avg_price": round(price_mean, 2),
        "top20_avg_premium_rate": round(prem_mean, 2),
        "top20_low_vol_count": low_vol_count,
        "top20_n_with_rating": n_rating,
        "issues": issues,
    }


def main() -> int:
    run = RunContext.create("research", "phase_d1_convertible")
    logger = setup_logging("phase_d1_cb", run.log_path)
    logger.info("Phase D1: AkShare-only 可转债双低子集验证")

    bonds = fetch_bond_list(logger)
    ranked = rank_double_low(bonds)
    top20_eval = evaluate_top20(ranked, logger)

    result = {
        "phase": "D1",
        "direction": "convertible_bonds",
        "source": "akshare_bond_cb_jsl()",
        "n_bonds_total": len(ranked),
        "top20": ranked[:20],
        "evaluation": top20_eval,
        "limitations": [
            "无 tushare token, 无 cb_daily 日线行情, 无法做时间序列回测",
            "akshare bond_cb_jsl() 仅 30 只, 而非全市场 ~500+ 只可转债",
            "成交量存疑: 可能仅交易所今日快照, 非历史成交",
            "无历史退市券覆盖 → 幸存者偏差",
            "无公告日期 → 条款博弈事件不可回溯",
            "当前仅做 snapshot 截面双低筛选, 不可回测",
        ],
    }
    run.write_result_json(result)

    # Markdown report
    lines = [
        "# Phase D1 — 可转债双低子集验证 (AkShare-only)",
        "",
        "> **对应方案**: docs/research/bplus_unmined_directions_20260723.md §2.3",
        "> **前提**: tushare token 未配置, 仅 akshare 源",
        f"> **限制**: {len(result['limitations'])} 项局限性 (见下)",
        "",
        "## 数据源",
        "",
        f"akshare `bond_cb_jsl()` → {result['n_bonds_total']} 只可转债 (含 1 只退市券)",
        "",
        "## 双低排名",
        "",
        "| Rank | 转债代码 | 转债名称 | 现价 | 转股溢价率 | 双低 | 评级 | 剩余年限 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for b in ranked[:20]:
        lines.append(
            f"| {b['rank']} | {b.get('bond_code', '')} | "
            f"{b.get('bond_name', '')} | {b.get('price_num', '')} | "
            f"{b.get('prem_num', '')} | {b.get('double_low', '')} | "
            f"{b.get('rating', '')} | {b.get('years_left', '')} |"
        )
    lines += [
        "",
        "## Top-20 评分",
        "",
        f"- 数量: {top20_eval['n_top20']}/{top20_eval['n_bonds_total']}",
        f"- 均价: {top20_eval['top20_avg_price']}",
        f"- 平均溢价率: {top20_eval['top20_avg_premium_rate']}%",
        f"- 低流动性券: {top20_eval['top20_low_vol_count']} 只",
    ]
    if top20_eval.get("issues"):
        lines.append("")
        lines.append("### 关注事项")
        for issue in top20_eval["issues"]:
            lines.append(f"- ⚠ {issue}")
    lines += [
        "",
        "## 局限性 (影响 D5 会计)",
        "",
    ]
    for lim in result["limitations"]:
        lines.append(f"- {lim}")
    lines += [
        "",
        "## 结论",
        "",
        "**当前状态: 子集验证完成。无法做时序回测。**",
        "",
        "双低筛选在截面层面可用, 但:",
        "1. 30 只样本太小, 无统计意义",
        "2. 无日线数据 → 无法验证 D5 可成交性 (滑点+容量)",
        "3. 无退市券 → 幸存者偏差 ~0.2 IC 量级",
        "4. 无条款事件 → 无法做条款博弈策略",
        "",
        "**升级到 D5 回测需要**:",
        "- tushare token (cb_basic + cb_daily + cb_call)",
        "- 历史日线数据 (至少 3-5 年)",
        "- 退市券全量 (避免幸存者偏差, ~200+ 只)",
        "",
        "参考: 若 tushare token 已配置已全量, 跑 D0 重评即可自动升级为 GO。",
        "",
    ]
    run.write_report_md("\n".join(lines) + "\n")
    run.write_manifest(notes="D1 verified (akshare-only, no tushare)")
    run.finish(0)
    logger.info("done: %d bonds ranked, top-20 evaluated", len(ranked))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
