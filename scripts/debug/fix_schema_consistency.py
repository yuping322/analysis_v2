#!/usr/bin/env python3
"""修复所有表的 schema 不一致问题

主要修复：date 列在部分分区有、部分分区没有的问题。
策略：在缺少 date 列的分区中，从分区目录名提取日期并添加为 data 列。
"""

import os
import sys
from datetime import datetime
import pandas as pd

MARKET_DATA_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"

# 需要修复的表及列的标准化顺序
# schema_variants 检测结果：有些分区有 date 列，有些没有
TABLES_TO_FIX = {
    "stock_daily": {
        "required_columns": ["symbol", "open", "high", "low", "close", "pre_close", "change", "change_pct", "amplitude", "volume", "amount", "turnover_rate", "adjust", "_source"],
        "has_date_issue": True,  # 2022-08-30 后缺少 date 列
    },
    "index_daily": {
        "required_columns": ["index_code", "open", "high", "low", "close", "volume", "amount", "_source"],
        "has_date_issue": True,  # 少量分区缺少 date
    },
    "index_valuation": {
        "required_columns": ["index_code", "pe", "pb", "dividend_yield", "_source"],
        "has_date_issue": True,  # 原始数据少，后来加了 date 列 - 这里是需要去除多余列+补齐 date
    },
    "industry_daily": {
        "required_columns": ["industry_code", "industry_name", "open", "high", "low", "close", "volume", "amount", "change_pct", "_source"],
        "has_date_issue": True,
    },
    "limit_data": {
        "required_columns": ["symbol", "limit_type", "limit_times", "first_time", "last_time", "open_times", "turnover_rate", "float_mkt_cap", "_source"],
        "has_date_issue": True,
    },
    "limit_up_pool": {
        "required_columns": ["symbol", "name", "limit_times", "first_limit_time", "last_limit_time", "open_times", "limit_reason", "turnover_rate", "float_mkt_cap", "pool_type", "_source"],
        "has_date_issue": True,
    },
    "limit_down_pool": {
        "required_columns": ["symbol", "name", "limit_time", "limit_reason", "turnover_rate", "_source"],
        "has_date_issue": True,
    },
    "fund_nav": {
        "required_columns": ["fund_code", "nav", "acc_nav", "daily_return", "_source"],
        "has_date_issue": True,
    },
}


def fix_table(table_name, config):
    """修复单个表的 schema 不一致"""
    table_path = os.path.join(MARKET_DATA_DIR, "daily", table_name)
    if not os.path.isdir(table_path):
        print(f"  ❌ {table_name}: 目录不存在")
        return 0

    parts = sorted(os.listdir(table_path))
    if not parts:
        print(f"  ❌ {table_name}: 空目录")
        return 0

    required_cols = config["required_columns"]
    fixed_count = 0
    date_col_added = 0
    extra_col_removed = 0

    for part in parts:
        fp = os.path.join(table_path, part, "data.parquet")
        if not os.path.exists(fp):
            continue

        try:
            df = pd.read_parquet(fp)
            date_str = part.replace("date=", "")
            modified = False

            # 1. 补齐缺少的 date 列
            if config.get("has_date_issue") and "date" not in df.columns:
                df["date"] = date_str
                modified = True
                date_col_added += 1

            # 2. 去除多余列（index_valuation 特殊情况）
            extra_cols = [c for c in df.columns if c not in required_cols and c != "date"]
            if extra_cols:
                df = df.drop(columns=extra_cols)
                modified = True
                extra_col_removed += len(extra_cols)

            # 3. 补全缺少的标准列
            missing_cols = [c for c in required_cols if c not in df.columns and c != "date"]
            if missing_cols:
                for c in missing_cols:
                    df[c] = None
                modified = True

            # 4. 列排序：标准列 + date (if exists) + _source
            final_cols = [c for c in required_cols if c in df.columns]
            if "date" in df.columns and "date" not in final_cols:
                final_cols.append("date")
            df = df[final_cols]
            
            # 5. 排序 + 去重
            sort_cols = [c for c in ["symbol", "index_code", "fund_code"] if c in df.columns]
            if sort_cols:
                df = df.sort_values(sort_cols).drop_duplicates(subset=sort_cols, keep="last")

            if modified:
                # 重新保存
                df.to_parquet(fp, index=False)
                fixed_count += 1

        except Exception as e:
            print(f"  ⚠️  {table_name}/{part}: 错误: {e}")

    if fixed_count > 0:
        print(f"  ✅ {table_name}: 修复 {fixed_count} 分区 (新增 date 列: {date_col_added}, 移除多余列: {extra_col_removed})")
    else:
        print(f"  ✅ {table_name}: 无需修复")
    
    return fixed_count


def main():
    print("=" * 60)
    print("  修复 Schema 不一致")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    total_fixed = 0
    for table_name, config in TABLES_TO_FIX.items():
        total_fixed += fix_table(table_name, config)

    print(f"\n总计修复: {total_fixed} 分区")
    return 0 if total_fixed >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
