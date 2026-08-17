#!/usr/bin/env python3
"""Phase 0 T0: 数据可用性扫描

扫描 ETF 择时所需的全部数据源,输出 availability_matrix.csv 作为后续因子可行性依据。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MARKET = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
OUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "etf_timing_p0"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def scan_table(rel: str, name: str, desc: str, dims: list[str]) -> dict:
    base = MARKET / rel
    if not base.exists():
        return {
            "table": name,
            "desc": desc,
            "dims": ",".join(dims),
            "exists": False,
            "n_dates": 0,
            "first_date": None,
            "last_date": None,
            "status": "MISSING",
        }
    dates = sorted(
        [
            p.name.split("=")[1]
            for p in base.iterdir()
            if p.is_dir() and p.name.startswith("date=")
        ]
    )
    n = len(dates)
    if n == 0:
        return {
            "table": name,
            "desc": desc,
            "dims": ",".join(dims),
            "exists": True,
            "n_dates": 0,
            "first_date": None,
            "last_date": None,
            "status": "EMPTY",
        }
    # check first parquet readability
    sample_path = base / f"date={dates[0]}" / "data.parquet"
    try:
        df = pd.read_parquet(sample_path)
        n_rows = len(df)
        cols = list(df.columns)
    except Exception as e:
        return {
            "table": name,
            "desc": desc,
            "dims": ",".join(dims),
            "exists": True,
            "n_dates": n,
            "first_date": dates[0],
            "last_date": dates[-1],
            "n_cols": 0,
            "cols": "",
            "status": f"READ_ERROR: {type(e).__name__}",
        }
    return {
        "table": name,
        "desc": desc,
        "dims": ",".join(dims),
        "exists": True,
        "n_dates": n,
        "first_date": dates[0],
        "last_date": dates[-1],
        "n_cols": len(cols),
        "cols": ",".join(cols[:10]),
        "status": "OK",
    }


TABLES = [
    ("etf_hist", "ETF 日线", "ETF OHLCV 数据,所有择时因子基础", ["D1", "D2"]),
    ("index_daily", "指数日线", "宽基指数 OHLCV (HS300/CSI500 等)", ["D1", "D3", "D5"]),
    ("industry_daily", "申万行业日线", "申万一级 28 个行业指数", ["D5"]),
    ("stock_daily", "全 A 日线", "上涨占比/AD Line 等 breadth", ["D3"]),
    ("north_money", "北向资金", "陆股通净流入,资金面", ["D4"]),
    ("margin_trading", "融资融券", "融资余额变化率", ["D4"]),
    ("money_flow", "资金流", "大单/中单/小单净流入", ["D4"]),
    ("index_valuation", "指数估值", "PE/PB/股息率 分位", ["D7"]),
    ("bond_yield", "债券收益率", "十债/期限利差/股债收益差", ["D8"]),
    ("macro_indicator", "宏观指标", "CPI/PPI/M2 等", ["D8"]),
    ("m2_supply", "M2 货币供应", "M2 同比", ["D8"]),
    ("social_financing", "社融", "社融同比", ["D8"]),
    ("pmi_index", "PMI", "制造业 PMI", ["D8"]),
    ("shibor_rate", "SHIBOR", "银行间利率", ["D8"]),
    ("cpi_data", "CPI", "消费者价格", ["D8"]),
    ("ppi_data", "PPI", "生产者价格", ["D8"]),
    ("gdp_data", "GDP", "GDP 数据", ["D8"]),
    ("currency_exchange_rate", "汇率", "美元指数", ["D8"]),
    ("gold_price", "黄金价格", "金价跨资产", ["D8"]),
    ("crude_oil", "原油", "原油跨资产", ["D8"]),
    ("commodity_futures_daily", "商品期货", "CRB 等", ["D8"]),
    ("dragon_tiger", "龙虎榜", "机构活跃度", ["D6"]),
    ("limit_up_pool", "涨停池", "涨停家数/连板", ["D6"]),
    ("limit_down_pool", "跌停池", "跌停家数", ["D6"]),
    ("news_sentiment_daily", "舆情情绪", "新闻情绪打分", ["D6"]),
    ("industry_news_sentiment", "行业舆情", "行业层面情绪", ["D6"]),
    ("concept_sentiment", "概念舆情", "概念层面情绪", ["D6"]),
    ("stock_hot_rank", "热门股", "市场关注度", ["D6"]),
    ("ah_premium", "A/H 折溢价", "A/H 折溢价指标", ["D10"]),
    ("foreign_trade", "外贸数据", "外贸进出口", ["D8"]),
    ("stock_valuation", "个股估值", "PE/PB 个股层 (聚合)", ["D7"]),
    ("block_trade", "大宗交易", "大宗折溢价", ["D4"]),
    ("fund_nav", "基金净值", "ETF NAV 数据", ["D10"]),
]


def main() -> int:
    rows = []
    for rel, _desc, why, dims in TABLES:
        print(f"scanning {rel}...", flush=True)
        rows.append(scan_table(rel, rel, why, dims))

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "availability_matrix.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Wrote {out_csv}")
    print(f"     {len(df)} rows. status distribution:")
    print(df["status"].value_counts().to_string())

    # JSON summary
    ok = df[df["status"] == "OK"]
    summary = {
        "total_tables": len(df),
        "ok_count": len(ok),
        "missing_count": int((df["status"] == "MISSING").sum()),
        "empty_count": int((df["status"] == "EMPTY").sum()),
        "read_error_count": int(df["status"].str.startswith("READ_ERROR").sum()),
        "dims_coverage": {
            dim: sorted(df[df["dims"].str.contains(dim, na=False)]["table"].tolist())
            for dim in ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10"]
        },
        "tables": rows,
    }
    (OUT_DIR / "availability_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
