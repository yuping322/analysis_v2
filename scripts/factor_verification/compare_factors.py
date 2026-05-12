#!/usr/bin/env python3
"""
因子对齐验证脚本

目标：对比商业源和我方计算的因子，找出差异

输出目录：data_cache/temp/factor_verification/

注意：不修改任何生产数据，只做诊断和验证
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "factor_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 数据目录
COMM_DATA_DIR = PROJECT_ROOT / "data_cache" / "ml_data" / "factors"
OUR_DATA_DIR = PROJECT_ROOT / "data_cache" / "factors"


# 股票代码映射：商业源 -> 我方
EXCHANGE_MAP = {
    'XSHE': 'SZ',  # 深交所
    'XSHG': 'SH',   # 上交所
}


def normalize_symbol(symbol: str, target_format: str = 'our') -> str:
    """转换股票代码格式

    target_format:
    - 'our': 转换为我们的格式 (002001.SZ)
    - 'comm': 转换为商业源格式 (002001.XSHE)
    """
    if target_format == 'our':
        # 商业源格式 -> 我们格式
        for comm_ex, our_ex in EXCHANGE_MAP.items():
            if comm_ex in symbol:
                return symbol.replace(comm_ex, our_ex)
    else:
        # 我们格式 -> 商业源格式
        for our_ex, comm_ex in EXCHANGE_MAP.items():
            if our_ex in symbol:
                return symbol.replace(our_ex, comm_ex)
    return symbol


def load_sample_data(date: str = "2024-01-02", n_stocks: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """加载对比数据"""
    year = date[:4]

    # 加载商业源数据
    comm_csv_path = COMM_DATA_DIR / year / f"factors_{date.replace('-', '')}.csv"
    if not comm_csv_path.exists():
        raise FileNotFoundError(f"商业源数据不存在: {comm_csv_path}")

    comm_df = pd.read_csv(comm_csv_path)
    comm_df = comm_df.rename(columns={
        'instrument': 'symbol',
        'trade_date': 'date'
    })

    # 转换商业源symbol格式 -> 我们的格式
    comm_df['symbol'] = comm_df['symbol'].apply(lambda x: normalize_symbol(x, 'our'))

    # 加载我方数据
    our_parquet_path = OUR_DATA_DIR / year / date / "factors.parquet"
    if not our_parquet_path.exists():
        raise FileNotFoundError(f"我方数据不存在: {our_parquet_path}")

    our_df = pd.read_parquet(our_parquet_path)

    print(f"商业源数据: {comm_df.shape[0]} 行, {comm_df.shape[1]} 列")
    print(f"我方数据: {our_df.shape[0]} 行, {our_df.shape[1]} 列")

    # 找到共同股票
    comm_symbols = set(comm_df['symbol'].unique())
    our_symbols = set(our_df['symbol'].unique())
    common_symbols = list(comm_symbols & our_symbols)
    print(f"共同股票数: {len(common_symbols)}")

    # 取样
    if len(common_symbols) > n_stocks:
        # 按市值分层采样
        np.random.seed(42)
        sample_symbols = np.random.choice(common_symbols, n_stocks, replace=False).tolist()
    else:
        sample_symbols = common_symbols

    comm_sample = comm_df[comm_df['symbol'].isin(sample_symbols)]
    our_sample = our_df[our_df['symbol'].isin(sample_symbols)]

    return comm_sample, our_sample


def find_matching_factors(comm_df: pd.DataFrame, our_df: pd.DataFrame, min_valid_count: int = 5) -> dict:
    """找出匹配的因子对

    Args:
        comm_df: 商业源数据
        our_df: 我方数据
        min_valid_count: 最小有效数据行数（避免对比只有少量数据的因子）
    """
    comm_cols = set(comm_df.columns) - {'symbol', 'date'}
    our_cols = set(our_df.columns) - {'symbol', 'date'}

    # 建立我方列的小写映射
    our_cols_lower = {col.lower(): col for col in our_cols}

    # 精确匹配
    exact_matches = {}
    for col in comm_cols:
        col_lower = col.lower()
        if col_lower in our_cols_lower:
            our_col = our_cols_lower[col_lower]
            # 检查我方数据是否有足够的有效值
            valid_count = our_df[our_col].notna().sum()
            if valid_count >= min_valid_count:
                exact_matches[col] = our_col

    return exact_matches


def compare_factor(comm_col: str, our_col: str, comm_df: pd.DataFrame, our_df: pd.DataFrame, min_valid: int = 5) -> dict:
    """对比单个因子"""
    # 合并数据，使用重命名避免列名冲突
    comm_subset = comm_df[['symbol', 'date', comm_col]].copy()
    comm_subset = comm_subset.rename(columns={comm_col: 'comm_value'})

    our_subset = our_df[['symbol', 'date', our_col]].copy()
    our_subset = our_subset.rename(columns={our_col: 'our_value'})

    merged = comm_subset.merge(our_subset, on=['symbol', 'date'], how='inner')

    if len(merged) < min_valid:
        return None

    comm_values = merged['comm_value'].values
    our_values = merged['our_value'].values

    # 过滤掉无效值
    valid_mask = ~(np.isnan(comm_values) | np.isnan(our_values) | np.isinf(comm_values) | np.isinf(our_values))
    if valid_mask.sum() < min_valid:
        return None

    comm_values = comm_values[valid_mask]
    our_values = our_values[valid_mask]

    # 计算统计量
    try:
        corr = np.corrcoef(comm_values, our_values)[0, 1]
    except:
        corr = np.nan

    try:
        rank_corr = pd.Series(comm_values).corr(pd.Series(our_values), method='spearman')
    except:
        rank_corr = np.nan

    # 完全一致的比例
    exact_mask = np.abs(comm_values - our_values) < 1e-6
    exact_pct = exact_mask.mean() * 100

    # 相对差异
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_diff = np.abs(our_values - comm_values) / (np.abs(comm_values) + 1e-10)
        rel_diff = np.nanmean(rel_diff)

    # ScaleR
    comm_std = np.nanstd(comm_values)
    our_std = np.nanstd(our_values)
    scale_r = our_std / comm_std if comm_std > 1e-10 else np.nan

    return {
        'comm_col': comm_col,
        'our_col': our_col,
        'n_valid': valid_mask.sum(),
        'corr': corr,
        'rank_corr': rank_corr,
        'exact_pct': exact_pct,
        'rel_diff': rel_diff,
        'scale_r': scale_r,
        'comm_mean': np.nanmean(comm_values),
        'our_mean': np.nanmean(our_values),
    }


def classify_factor(result: dict) -> str:
    """分类因子问题"""
    if result is None:
        return 'INSUFFICIENT_DATA'

    corr = result['corr']
    scale_r = result['scale_r']
    exact_pct = result['exact_pct']

    if np.isnan(corr) or np.isnan(scale_r):
        return 'INSUFFICIENT_DATA'

    if exact_pct > 99:
        return 'EXACT'
    elif exact_pct > 95:
        return 'CLOSE'
    elif corr > 0.99:
        return 'SMALL_BIAS'
    elif corr > 0.9:
        return 'FORMULA_TWEAK'
    elif corr > 0.5:
        return 'FORMULA_DIFF'
    elif scale_r > 100 or scale_r < 0.01:
        return 'SCALE_MISMATCH'
    else:
        return 'UNCORRELATED'


def main(date: str = "2024-01-02", n_stocks: int = 30):
    print(f"\n{'='*60}")
    print(f"因子对齐验证 - {date}")
    print(f"{'='*60}\n")

    # 加载数据
    comm_df, our_df = load_sample_data(date, n_stocks)

    # 找出匹配的因子
    matches = find_matching_factors(comm_df, our_df)
    print(f"\n找到 {len(matches)} 个匹配的因子\n")

    # 逐因子对比
    results = []
    for comm_col, our_col in matches.items():
        result = compare_factor(comm_col, our_col, comm_df, our_df)
        if result:
            result['status'] = classify_factor(result)
            results.append(result)

    # 转为DataFrame
    results_df = pd.DataFrame(results)

    if len(results_df) == 0:
        print("\n没有找到可比较的因子！")
        print("可能原因：")
        print("  1. 我方Parquet数据在该日期没有足够的有效因子")
        print("  2. 因子计算管道可能只覆盖部分股票")
        return results_df

    # 按状态分组统计
    print("\n" + "="*60)
    print("分类统计")
    print("="*60)
    status_counts = results_df['status'].value_counts()
    for status, count in status_counts.items():
        print(f"  {status}: {count}")

    # 保存详细结果
    output_file = OUTPUT_DIR / f"comparison_{date}.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\n详细结果已保存到: {output_file}")

    # 分类输出
    for status in ['EXACT', 'CLOSE', 'SMALL_BIAS', 'FORMULA_TWEAK', 'FORMULA_DIFF', 'SCALE_MISMATCH', 'UNCORRELATED']:
        subset = results_df[results_df['status'] == status].sort_values('corr', ascending=True)
        if len(subset) > 0:
            print(f"\n{status} ({len(subset)} 个):")
            for _, row in subset.head(10).iterrows():
                print(f"  {row['comm_col']:40s} corr={row['corr']:.4f} scale_r={row['scale_r']:.2f} exact%={row['exact_pct']:.1f}")
            if len(subset) > 10:
                print(f"  ... 还有 {len(subset) - 10} 个")

    return results_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='因子对齐验证')
    parser.add_argument('--date', '-d', default='2024-01-02', help='日期 YYYY-MM-DD')
    parser.add_argument('--n-stocks', '-n', type=int, default=30, help='采样股票数')
    args = parser.parse_args()

    main(args.date, args.n_stocks)
