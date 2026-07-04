#!/usr/bin/env python3
"""修复剩余的数据问题

1. index_weight schema 不一致（1个分区缺少date列）
2. fund_nav schema 不一致（1个分区多change_pct列）
3. concept_list/concept_member 从 Hive 分区格式转换为 flat parquet 文件
"""

import os
import sys
from datetime import datetime
import pandas as pd

MARKET_DATA_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"
CACHE_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache"


def fix_index_weight():
    """修复 index_weight: 1个分区（date=2026-07-02）缺少 date 列"""
    print("\n1. 修复 index_weight schema...")
    table_path = os.path.join(MARKET_DATA_DIR, "daily", "index_weight")
    if not os.path.isdir(table_path):
        print("  目录不存在，跳过")
        return

    fixed = 0
    for part in sorted(os.listdir(table_path)):
        if not part.startswith("date="):
            continue
        fp = os.path.join(table_path, part, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            df = pd.read_parquet(fp)
            if "date" not in df.columns:
                date_str = part.replace("date=", "")
                df["date"] = date_str
                df = df[["_source", "date", "index_code", "symbol", "weight"]]  # 标准化列顺序
                df.to_parquet(fp, index=False)
                fixed += 1
                print(f"  ✅ {part}: 添加 date 列")
        except Exception as e:
            print(f"  ⚠️  {part}: {e}")

    if fixed == 0:
        print("  无需修复")


def fix_fund_nav():
    """修复 fund_nav: 1个分区多 change_pct 列（统一 schema）"""
    print("\n2. 修复 fund_nav schema...")
    table_path = os.path.join(MARKET_DATA_DIR, "daily", "fund_nav")
    if not os.path.isdir(table_path):
        print("  目录不存在，跳过")
        return

    fixed = 0
    for part in sorted(os.listdir(table_path)):
        if not part.startswith("date="):
            continue
        fp = os.path.join(table_path, part, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            df = pd.read_parquet(fp)
            cols = list(df.columns)

            # 统一为标准列：_source, acc_nav, daily_return, date, fund_code, nav
            standard_cols = ["_source", "acc_nav", "daily_return", "date", "fund_code", "nav"]
            missing = [c for c in standard_cols if c not in cols]
            extra = [c for c in cols if c not in standard_cols]

            if missing or extra:
                for c in missing:
                    df[c] = None
                df = df[[c for c in standard_cols if c in df.columns]]
                df = df[standard_cols]  # 确保列顺序
                df.to_parquet(fp, index=False)
                fixed += 1
                print(f"  ✅ {part}: {'+ ' + ', '.join(missing) if missing else ''}{' - ' + ', '.join(extra) if extra else ''}")
        except Exception as e:
            print(f"  ⚠️  {part}: {e}")

    if fixed == 0:
        print("  无需修复")


def fix_concept_format():
    """将 concept_list/concept_member 从 Hive 分区转换为 flat parquet 文件"""
    print("\n3. 转换 concept_list/concept_member 为 flat parquet 格式...")
    meta_dir = os.path.join(MARKET_DATA_DIR, "meta")

    for table_name in ["concept_list", "concept_member"]:
        table_path = os.path.join(meta_dir, table_name)
        if not os.path.isdir(table_path):
            print(f"  ❌ {table_name}: 目录不存在")
            continue

        # 读取所有分区
        all_dfs = []
        for part in sorted(os.listdir(table_path)):
            if part.startswith("."):
                continue
            fp = os.path.join(table_path, part, "data.parquet")
            if not os.path.exists(fp):
                continue
            try:
                df = pd.read_parquet(fp)
                all_dfs.append(df)
            except Exception as e:
                print(f"  ⚠️  {table_name}/{part}: {e}")

        if not all_dfs:
            print(f"  ❌ {table_name}: 无数据")
            continue

        combined = pd.concat(all_dfs, ignore_index=True)
        if "fetch_date" in combined.columns:
            combined = combined.drop(columns=["fetch_date"])
        combined = combined.drop_duplicates()

        # 清除旧的分区目录
        import shutil
        backup_path = table_path + "_bak"
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)

        # 先备份旧目录
        shutil.copytree(table_path, backup_path)
        shutil.rmtree(table_path)

        # 保存为 flat parquet 文件
        os.makedirs(table_path, exist_ok=True)
        fp = os.path.join(table_path, f"{table_name}.parquet")
        combined.to_parquet(fp, index=False)
        print(f"  ✅ {table_name}: {len(combined):,} rows → {fp}")

        # 验证
        verify = pd.read_parquet(fp)
        print(f"     验证: {len(verify):,} rows, cols={list(verify.columns)}")


def main():
    print("=" * 60)
    print("  修复剩余的数据问题")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    fix_index_weight()
    fix_fund_nav()
    fix_concept_format()

    print("\n" + "=" * 60)
    print("  修复完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
