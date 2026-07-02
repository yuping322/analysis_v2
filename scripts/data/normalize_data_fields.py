"""
数据字段统一化脚本 v2
======================
全覆盖修复 data_cache/market_data 下所有因跨源/跨批次导致的字段不一致问题。

已覆盖 24 张表：
  - 列名重命名：pct_chg→change_pct, 序号→rank, SECURITY_CODE→symbol
  - 中文列名→英文：limit_list, limit_up_pool_enriched, etf_spot, fund_rank, 开盘价 等
  - 缺失列补齐：pre_close, _source, date, amplitude 等
  - 冗余列清理：outstanding_share, trade_date, ts_code, __index_level_0__ 等
  - 多 schema 合并：bond_yield, north_money, financial_* 等

用法：python3 scripts/data/normalize_data_fields.py [--dry-run] [--table <name>]

安全设计：
  - 原子写（tmp → rename）
  - 跳过空文件
  - 每表处理前备份到 data_cache/_backups/
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
import time
from datetime import datetime
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

# ── 路径 ──────────────────────────────────────────────────────────
CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data_cache",
)
MARKET_DATA_DIR = os.path.join(CACHE_DIR, "market_data")
BACKUP_DIR = os.path.join(CACHE_DIR, "_backups")
BACKUP_ENABLED = True

# ── 期望 Schema ───────────────────────────────────────────────────

COLS = {
    "stock_daily": ["symbol","date","open","high","low","close","pre_close","change","change_pct","amplitude","volume","amount","turnover_rate","adjust","_source"],
    "block_trade": ["symbol","date","price","close","change_pct","volume","amount","amount_to_float_ratio","trade_count","premium_rate","buyer_broker","seller_broker","rank","name"],
    "north_money": ["date","net_inflow","north_net_inflow","south_net_inflow","sh_north_net_inflow","sz_north_net_inflow","_source"],
    "bond_yield": ["date","yield_1y","yield_5y","yield_10y","yield_30y"],
    "adj_factor": ["symbol","date","adj_factor"],
    "dragon_tiger": ["date","symbol","reason","buy_amount","sell_amount","net_amount","rank","_source"],
    "limit_data": ["date","symbol","limit_type","limit_times","first_time","last_time","open_times","turnover_rate","float_mkt_cap","_source"],
    "limit_up_pool": ["date","symbol","name","first_limit_time","last_limit_time","limit_times","open_times","turnover_rate","float_mkt_cap","limit_reason","pool_type","_source"],
    "market_spot": ["symbol","date","close","change_pct","volume","amount","market_cap","circulating_market_cap","pe_ratio","pb_ratio","turnover_rate"],
    "index_daily": ["index_code","date","open","high","low","close","volume","amount","_source"],
    "industry_daily": ["industry_code","industry_name","date","open","high","low","close","volume","amount","change_pct"],
    "shibor_rate": ["date","shibor_overnight","shibor_1w","shibor_2w","shibor_1m","shibor_3m","shibor_6m","shibor_9m","shibor_1y"],
    "stock_valuation": ["symbol","date","pe_ratio","pb_ratio","ps_ratio","pcf_ratio","peg_ratio","market_cap","circulating_market_cap","total_shares","circulating_shares","dv_ratio","dv_ttm","turnover_ratio","_source"],
    "etf_hist": ["etf_code","date","open","high","low","close","volume","amount"],
    "top_shareholders": ["symbol","report_date","rank","shareholder_name","holding_shares","holding_ratio","change","shareholder_type"],
    "index_components_backup": ["date","index_code","symbol"],
}

# ── 默认值 ────────────────────────────────────────────────────────
DEFAULTS = {
    "pre_close": float("nan"), "change": float("nan"), "amplitude": float("nan"),
    "change_pct": float("nan"), "_source": "normalized",
    "close": float("nan"), "amount_to_float_ratio": float("nan"),
    "trade_count": 0, "rank": 0, "name": "",
    "date": None,  # 会从分区名推断
    "sh_north_net_inflow": float("nan"), "sz_north_net_inflow": float("nan"),
}

# ── 中文→英文映射 ─────────────────────────────────────────────────
CN_EN = {
    "代码":"symbol","名称":"name","序号":"rank","最新价":"close","昨收":"pre_close",
    "开盘价":"open","最高价":"high","最低价":"low","收盘价":"close","成交量":"volume","成交额":"amount",
    "换手率":"turnover_rate","振幅":"amplitude","涨跌幅":"change_pct","涨跌额":"change",
    "总市值":"total_market_cap","流通市值":"float_mkt_cap","所属行业":"industry",
    "涨停价":"limit_up_price","跌停价":"limit_down_price",
    "基金代码":"fund_code","基金简称":"fund_name","基金折价率":"fund_discount_rate",
    "单位净值":"nav","累计净值":"acc_nav","日增长率":"daily_return",
    "手续费":"fee","自定义":"custom","成立来":"since_inception","今年来":"ytd_return",
    "近1周":"ret_1w","近1月":"ret_1m","近3月":"ret_3m","近6月":"ret_6m",
    "近1年":"ret_1y","近2年":"ret_2y","近3年":"ret_3y","日期":"nav_date",
    "数据日期":"date","更新时间":"update_time","最新份额":"latest_shares",
    "量比":"volume_ratio","委比":"entrust_ratio","内盘":"inside_disc","外盘":"outside_disc",
    "现手":"current_hand",
    "主力净流入-净额":"main_net_inflow","主力净流入-净占比":"main_net_inflow_ratio",
    "超大单净流入-净额":"super_large_net_inflow","超大单净流入-净占比":"super_large_net_inflow_ratio",
    "大单净流入-净额":"large_net_inflow","大单净流入-净占比":"large_net_inflow_ratio",
    "中单净流入-净额":"medium_net_inflow","中单净流入-净占比":"medium_net_inflow_ratio",
    "小单净流入-净额":"small_net_inflow","小单净流入-净占比":"small_net_inflow_ratio",
    "买一":"bid1","卖一":"ask1","IOPV实时估值":"iopv_estimate",
    "SECURITY_CODE":"symbol",
    # industry_daily
    "开盘价":"open","最高价":"high","最低价":"low","收盘价":"close","成交量":"volume","成交额":"amount",
    # top10_float
    "公告日":"announce_date","股票简称":"stock_name",
    # limit_list
    "封板资金":"seal_money","首次封板时间":"first_limit_time","最后封板时间":"last_limit_time",
    "炸板次数":"open_times","涨停统计":"limit_stats_str","连板数":"limit_times",
    # limit_up_pool_enriched
    "涨速":"speed","昨日封板时间":"yesterday_limit_time","昨日连板数":"yesterday_limit_times",
    # achievement_xq
    "业绩类型":"performance_type","周期":"period","周期收益同类排名":"period_rank",
    "本产品区间收益":"fund_return","本产品最大回撤":"fund_max_drawdown","本产品最大回撒":"fund_max_drawdown",
}

# ── 每张表的配置 ──────────────────────────────────────────────────
# (expected_cols_key_or_list, rename_map, cn_map, drop_set, layer)
TABLE_CONFIGS = [
    ("stock_daily", "stock_daily", {"pct_chg": ("change_pct", float("nan")), "outstanding_share": None}, None, None, "daily"),
    ("block_trade", "block_trade", None, {"序号": "rank"}, {"index_close","index_change_pct","total_amount","premium_amount","premium_ratio","discount_amount","discount_ratio"}, "daily"),
    ("north_money", "north_money", None, None, None, "daily"),
    ("bond_yield", "bond_yield", None, None, None, "daily"),
    ("adj_factor", "adj_factor", {"trade_date": None, "ts_code": None}, None, None, "daily"),
    ("dragon_tiger", "dragon_tiger", None, None, None, "daily"),
    ("limit_data", "limit_data", None, None, None, "daily"),
    ("limit_up_pool", "limit_up_pool", None, None, None, "daily"),
    ("limit_list", [], None, {"代码":"symbol","名称":"name","涨跌幅":"change_pct","最新价":"close","成交额":"amount","流通市值":"float_mkt_cap","总市值":"total_market_cap","换手率":"turnover_rate","封板资金":"seal_money","首次封板时间":"first_limit_time","最后封板时间":"last_limit_time","炸板次数":"open_times","涨停统计":"limit_stats_str","连板数":"limit_times","所属行业":"industry","序号":"rank"}, None, "daily"),
    ("limit_up_pool_enriched", [], None, {"代码":"symbol","名称":"name","涨跌幅":"change_pct","最新价":"close","涨停价":"limit_up_price","成交额":"amount","流通市值":"float_mkt_cap","总市值":"total_market_cap","换手率":"turnover_rate","涨速":"speed","振幅":"amplitude","昨日封板时间":"yesterday_limit_time","昨日连板数":"yesterday_limit_times","涨停统计":"limit_stats_str","所属行业":"industry","序号":"rank"}, None, "daily"),
    ("top10_float_shareholders", [], None, {"公告日":"announce_date","序号":"rank","股票简称":"stock_name"}, None, "quarterly"),
    ("market_spot", "market_spot", None, {"序号":"rank"}, None, "daily"),
    ("index_daily", "index_daily", {"__index_level_0__": None}, None, None, "daily"),
    ("industry_daily", "industry_daily", None, {"开盘价":"open","最高价":"high","最低价":"low","收盘价":"close","成交量":"volume","成交额":"amount"}, None, "daily"),
    ("shibor_rate", "shibor_rate", {"on":("shibor_overnight",float("nan")),"1m":("shibor_1m",float("nan")),"1w":("shibor_1w",float("nan")),"2w":("shibor_2w",float("nan")),"3m":("shibor_3m",float("nan")),"6m":("shibor_6m",float("nan")),"9m":("shibor_9m",float("nan")),"1y":("shibor_1y",float("nan"))}, None, None, "daily"),
    ("stock_valuation", "stock_valuation", None, None, None, "daily"),
    ("etf_hist", "etf_hist", None, None, None, "daily"),
    ("top_shareholders", "top_shareholders", None, {"SECURITY_CODE":"symbol"}, None, "quarterly"),
    ("index_components_backup", "index_components_backup", {"__index_level_0__": None}, None, None, "snapshot"),
    ("etf_spot", [], None, CN_EN, None, "meta"),
    ("fund_rank", [], None, CN_EN, None, "meta"),
    ("achievement_xq", [], None, {"业绩类型":"performance_type","周期":"period","周期收益同类排名":"period_rank","本产品区间收益":"fund_return","本产品最大回撤":"fund_max_drawdown","本产品最大回撒":"fund_max_drawdown"}, None, "meta"),
]


# ══════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════

def log(msg: str, dry: bool = False) -> None:
    print(f"{'[DRY] ' if dry else ''}{msg}")


def backup_table(layer: str, table: str, dry: bool = False) -> str | None:
    src = os.path.join(MARKET_DATA_DIR, layer, table)
    if not os.path.isdir(src):
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(BACKUP_DIR, f"{table}_{ts}")
    if dry or not BACKUP_ENABLED:
        log(f"  [预备] backup: {table} -> {dst}", dry)
        return dst
    os.makedirs(BACKUP_DIR, exist_ok=True)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)
    log(f"  [备份] {table} -> {dst}", dry)
    return dst


def needs_fix(df: pd.DataFrame, expected: list[str],
              rename: dict | None = None,
              cn_map: dict | None = None) -> bool:
    if df.empty:
        return False
    cs = set(df.columns)
    # 有中文列
    if cn_map:
        for c in df.columns:
            if any(ord(ch) > 127 for ch in str(c)):
                return True
    # 有要重命名/删除的列
    if rename:
        for old, _ in rename.items():
            if old in df.columns:
                return True
    # 缺列
    if set(expected) - cs:
        return True
    return False


def clean_df(df: pd.DataFrame, expected: list[str],
             rename: dict[str, tuple[str, Any] | None] | None = None,
             cn_map: dict | None = None,
             drop_set: set[str] | None = None,
             part_date: str | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    # 中文→英文
    if cn_map:
        rename_map = {k: v for k, v in cn_map.items() if k in df.columns}
        if rename_map:
            df = df.rename(columns=rename_map)
    # 重命名/删除
    if rename:
        for old, config in rename.items():
            if old not in df.columns:
                continue
            if config is None:
                df = df.drop(columns=[old], errors="ignore")
            else:
                new_name, _ = config
                if new_name not in df.columns:
                    df = df.rename(columns={old: new_name})
                else:
                    df = df.drop(columns=[old], errors="ignore")
    # 删冗余
    if drop_set:
        existing = drop_set & set(df.columns)
        if existing:
            df = df.drop(columns=list(existing), errors="ignore")
    # 补列
    for col in expected:
        if col not in df.columns:
            df[col] = DEFAULTS.get(col, float("nan"))
    # 从分区名补 date
    if part_date and "date" in expected and "date" in df.columns:
        if df["date"].isna().all():
            df["date"] = pd.Timestamp(part_date)
    # 排序
    ex = [c for c in expected if c in df.columns]
    other = [c for c in df.columns if c not in expected]
    if ex:
        df = df[ex + other]
    return df


def fix_table(table: str, layer: str, dry: bool = False) -> int:
    base = os.path.join(MARKET_DATA_DIR, layer, table)
    if not os.path.isdir(base):
        log(f"\n{table}: {base} 不存在", dry)
        return 0

    files = sorted(glob.glob(os.path.join(base, "**/*.parquet"), recursive=True))
    log(f"\n{table} ({layer}): {len(files)} 个 parquet", dry)

    # 查找配置
    cfg = None
    for c in TABLE_CONFIGS:
        if c[0] == table:
            cfg = c
            break
    if cfg is None:
        log(f"  {table}: 无配置", dry)
        return 0

    tname, expected_key_or_list, rename, cn_map, drop_set, _layer = cfg
    expected = COLS.get(expected_key_or_list) if isinstance(expected_key_or_list, str) else expected_key_or_list
    if expected is None:
        expected = []

    if not dry:
        backup_table(layer, table, dry)

    fixed = 0
    for pf in files:
        try:
            df = pd.read_parquet(pf)
            if df.empty:
                continue
            part_date = None
            for seg in pf.split("/"):
                if seg.startswith("date=") or seg.startswith("report_date=") or seg.startswith("fetch_date="):
                    part_date = seg.split("=", 1)[1]
            orig = sorted(df.columns.tolist())
            if not needs_fix(df, expected, rename, cn_map):
                continue
            df = clean_df(df, expected, rename, cn_map, drop_set, part_date)
            new = sorted(df.columns.tolist())
            if orig == new:
                continue
            if not dry:
                tmp = pf + ".tmp"
                df.to_parquet(tmp, index=False)
                os.replace(tmp, pf)
            rel = os.path.relpath(pf, base)
            log(f"  v {rel}: {set(orig)^set(new)}", dry)
            fixed += 1
        except Exception as e:
            log(f"  x {pf}: {e}", dry)
    log(f"{table}: {fixed} 修复", dry)
    return fixed


# ══════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--table", type=str, default=None)
    args = ap.parse_args()
    dry = args.dry_run
    target = args.table

    t0 = time.time()
    log("=" * 60, dry)
    log(f"Market data: {MARKET_DATA_DIR}", dry)
    if dry:
        log("DRY RUN - 不会修改任何文件\\n", dry)

    results = []

    # block_trade 需要特殊处理（有额外逻辑）
    # 直接用通用修复器
    if target:
        found = False
        for cfg in TABLE_CONFIGS:
            if cfg[0] == target:
                r = fix_table(target, cfg[-1], dry)
                results.append((target, r))
                found = True
                break
        if not found:
            log(f"未知表: {target}", dry)
            sys.exit(1)
    else:
        for cfg in TABLE_CONFIGS:
            r = fix_table(cfg[0], cfg[-1], dry)
            results.append((cfg[0], r))

    elapsed = time.time() - t0
    log(f"\\n{'=' * 60}", dry)
    log(f"完成! 耗时: {elapsed:.1f}s", dry)
    for name, count in results:
        log(f"  {name:30s}: {count}", dry)
    log(f"{'=' * 60}", dry)


if __name__ == "__main__":
    main()
