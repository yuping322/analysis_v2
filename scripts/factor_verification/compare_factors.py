#!/usr/bin/env python3
"""
因子对齐验证脚本 — 增强版

目标：对比商业源和我方计算的因子，找出差异

用法:
  # 30只股票采样（快速诊断）
  python compare_factors.py --date 2024-01-02 --n-stocks 30

  # 全量股票（~900只，高置信度）
  python compare_factors.py --date 2024-01-02 --full-universe

  # 多日期验证
  python compare_factors.py --dates 2024-01-02,2024-04-01,2024-06-04,2024-10-08 --n-stocks 200

  # 多日期全量
  python compare_factors.py --dates 2024-01-02,2024-04-01 --full-universe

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
        for comm_ex, our_ex in EXCHANGE_MAP.items():
            if comm_ex in symbol:
                return symbol.replace(comm_ex, our_ex)
    else:
        for our_ex, comm_ex in EXCHANGE_MAP.items():
            if our_ex in symbol:
                return symbol.replace(our_ex, comm_ex)
    return symbol


def load_comm_data(date: str) -> pd.DataFrame:
    """加载商业源数据"""
    year = date[:4]
    comm_csv_path = COMM_DATA_DIR / year / f"factors_{date.replace('-', '')}.csv"
    if not comm_csv_path.exists():
        raise FileNotFoundError(f"商业源数据不存在: {comm_csv_path}")

    comm_df = pd.read_csv(comm_csv_path)
    comm_df = comm_df.rename(columns={
        'instrument': 'symbol',
        'trade_date': 'date'
    })
    comm_df['symbol'] = comm_df['symbol'].apply(lambda x: normalize_symbol(x, 'our'))
    return comm_df


def load_our_data(date: str) -> pd.DataFrame:
    """加载我方数据"""
    year = date[:4]
    our_parquet_path = OUR_DATA_DIR / year / date / "factors.parquet"
    if not our_parquet_path.exists():
        raise FileNotFoundError(f"我方数据不存在: {our_parquet_path}")
    return pd.read_parquet(our_parquet_path)


def find_common_symbols(comm_df: pd.DataFrame, our_df: pd.DataFrame) -> list:
    """找出共同股票"""
    comm_symbols = set(comm_df['symbol'].unique())
    our_symbols = set(our_df['symbol'].unique())
    common = list(comm_symbols & our_symbols)
    return common


def sample_symbols(common_symbols: list, n_stocks: int = 30) -> list:
    """从共同股票中采样"""
    if len(common_symbols) <= n_stocks:
        return common_symbols
    np.random.seed(42)
    return np.random.choice(common_symbols, n_stocks, replace=False).tolist()


def find_matching_factors(comm_df: pd.DataFrame, our_df: pd.DataFrame, min_valid_count: int = 5) -> dict:
    """找出匹配的因子对

    Args:
        comm_df: 商业源数据
        our_df: 我方数据
        min_valid_count: 最小有效数据行数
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
            valid_count = our_df[our_col].notna().sum()
            if valid_count >= min_valid_count:
                exact_matches[col] = our_col

    return exact_matches


def compare_factor(comm_col: str, our_col: str, comm_df: pd.DataFrame, our_df: pd.DataFrame, min_valid: int = 5) -> dict:
    """对比单个因子"""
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
    n_valid = valid_mask.sum()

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
        'n_valid': n_valid,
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
    elif corr > -0.5:
        return 'UNCORRELATED'
    else:
        return 'NEGATIVE_CORR'  # corr < -0.5, possible sign reversal


def process_date(date: str, sample_symbols: list) -> pd.DataFrame:
    """处理单个日期"""
    print(f"\n  Loading data for {date}...")
    comm_df = load_comm_data(date)
    our_df = load_our_data(date)

    # 过滤到采样股票
    comm_sample = comm_df[comm_df['symbol'].isin(sample_symbols)]
    our_sample = our_df[our_df['symbol'].isin(sample_symbols)]

    print(f"  Commercial: {comm_sample.shape[0]} rows, Our: {our_sample.shape[0]} rows")

    # 找出匹配的因子
    matches = find_matching_factors(comm_sample, our_sample)
    print(f"  Matched factors: {len(matches)}")

    # 逐因子对比
    results = []
    for comm_col, our_col in matches.items():
        result = compare_factor(comm_col, our_col, comm_sample, our_sample)
        if result:
            result['status'] = classify_factor(result)
            result['date'] = date
            results.append(result)

    results_df = pd.DataFrame(results)

    if len(results_df) > 0:
        # 保存单日期结果
        output_file = OUTPUT_DIR / f"comparison_{date}.csv"
        results_df.to_csv(output_file, index=False)
        print(f"  Saved: {output_file}")
        print(f"  Status distribution: {results_df['status'].value_counts().to_dict()}")

    return results_df


def aggregate_results(all_results: dict) -> pd.DataFrame:
    """汇总多日期结果"""
    if not all_results:
        return pd.DataFrame()

    # 合并所有日期的结果
    combined = pd.concat(all_results.values(), ignore_index=True)

    # 按因子计算跨日期统计
    summary = combined.groupby('comm_col').agg(
        n_dates=('date', 'nunique'),
        total_valid=('n_valid', 'sum'),
        mean_corr=('corr', 'mean'),
        min_corr=('corr', 'min'),
        max_corr=('corr', 'max'),
        mean_rank_corr=('rank_corr', 'mean'),
        mean_exact_pct=('exact_pct', 'mean'),
        mean_scale_r=('scale_r', 'mean'),
        dominant_status=('status', lambda x: x.value_counts().index[0]),
    ).reset_index()

    # 添加状态稳定性：跨日期状态一致的比例
    def status_stability(series):
        counts = series.value_counts()
        return counts.iloc[0] / len(series) if len(series) > 0 else 0

    stability = combined.groupby('comm_col')['status'].agg(status_stability).reset_index()
    stability.columns = ['comm_col', 'status_stability']
    summary = summary.merge(stability, on='comm_col')

    summary = summary.sort_values('mean_corr')

    # 保存汇总
    output_file = OUTPUT_DIR / "multi_date_summary.csv"
    summary.to_csv(output_file, index=False)
    print(f"\nMulti-date summary saved: {output_file}")

    return summary


def print_results_summary(results_df: pd.DataFrame, label: str = ""):
    """打印结果汇总"""
    if len(results_df) == 0:
        print(f"\n{label}No results to report.")
        return

    print(f"\n{'='*60}")
    print(f"Results Summary {label}")
    print(f"{'='*60}")

    status_order = ['EXACT', 'CLOSE', 'SMALL_BIAS', 'FORMULA_TWEAK',
                    'FORMULA_DIFF', 'UNCORRELATED', 'NEGATIVE_CORR', 'INSUFFICIENT_DATA']
    status_counts = results_df['status'].value_counts()
    for status in status_order:
        if status in status_counts:
            count = status_counts[status]
            pct = count / len(results_df) * 100
            print(f"  {status:20s}: {count:4d} ({pct:5.1f}%)")

    # 关键异常输出
    negative = results_df[results_df['status'] == 'NEGATIVE_CORR'].sort_values('corr')
    if len(negative) > 0:
        print(f"\n  NEGATIVE_CORR (符号可能反向):")
        for _, row in negative.iterrows():
            print(f"    {row['comm_col']:40s} corr={row['corr']:.4f}")

    uncorr = results_df[results_df['status'] == 'UNCORRELATED'].sort_values('corr')
    if len(uncorr) > 0:
        print(f"\n  UNCORRELATED (top 10 by corr):")
        for _, row in uncorr.head(10).iterrows():
            print(f"    {row['comm_col']:40s} corr={row['corr']:.4f} scale_r={row['scale_r']:.2f}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='因子对齐验证 - 增强版')
    parser.add_argument('--date', '-d', default='2024-01-02', help='单日期 YYYY-MM-DD')
    parser.add_argument('--dates', type=str, help='多日期，逗号分隔: YYYY-MM-DD,YYYY-MM-DD')
    parser.add_argument('--n-stocks', '-n', type=int, default=30, help='采样股票数')
    parser.add_argument('--full-universe', '-f', action='store_true', help='全量股票（不采样）')
    parser.add_argument('--min-valid', type=int, default=5, help='最小有效数据点')
    args = parser.parse_args()

    # 确定日期列表
    if args.dates:
        dates = [d.strip() for d in args.dates.split(',')]
    else:
        dates = [args.date]

    print(f"{'='*60}")
    print(f"因子对齐验证")
    print(f"日期: {dates}")
    if args.full_universe:
        print(f"模式: 全量股票")
    else:
        print(f"模式: 采样 {args.n_stocks} 只股票")
    print(f"{'='*60}")

    all_results = {}

    for date in dates:
        print(f"\n{'='*60}")
        print(f"处理日期: {date}")
        print(f"{'='*60}")

        # 加载数据
        comm_df = load_comm_data(date)
        our_df = load_our_data(date)

        print(f"商业源数据: {comm_df.shape[0]} 行, {comm_df.shape[1]} 列, "
              f"{comm_df['symbol'].nunique()} 只股票")
        print(f"我方数据: {our_df.shape[0]} 行, {our_df.shape[1]} 列, "
              f"{our_df['symbol'].nunique()} 只股票")

        common_symbols = find_common_symbols(comm_df, our_df)
        print(f"共同股票数: {len(common_symbols)}")

        if len(common_symbols) == 0:
            print("WARNING: 没有共同股票！跳过此日期。")
            continue

        # 采样或全量
        if args.full_universe:
            selected_symbols = common_symbols
        else:
            selected_symbols = sample_symbols(common_symbols, args.n_stocks)

        print(f"使用股票数: {len(selected_symbols)}")

        # 过滤
        comm_sample = comm_df[comm_df['symbol'].isin(selected_symbols)]
        our_sample = our_df[our_df['symbol'].isin(selected_symbols)]

        print(f"过滤后: {comm_sample.shape[0]} 行, {our_sample.shape[0]} 行")

        # 匹配因子
        matches = find_matching_factors(comm_sample, our_sample, min_valid_count=args.min_valid)
        print(f"匹配因子数: {len(matches)}")

        if len(matches) == 0:
            print("WARNING: 没有匹配因子！")
            continue

        # 逐因子对比
        results = []
        for comm_col, our_col in matches.items():
            result = compare_factor(comm_col, our_col, comm_sample, our_sample,
                                    min_valid=args.min_valid)
            if result:
                result['status'] = classify_factor(result)
                result['date'] = date
                results.append(result)

        results_df = pd.DataFrame(results)

        if len(results_df) == 0:
            print("警告: 所有因子都因数据不足被跳过")
            continue

        # 打印汇总
        print_results_summary(results_df, f"[{date}]")

        # 保存
        output_file = OUTPUT_DIR / f"comparison_{date}.csv"
        results_df.to_csv(output_file, index=False)
        print(f"\n详细结果已保存: {output_file}")

        # 保存摘要
        summary = results_df.groupby('status').agg(
            count=('corr', 'count'),
            mean_corr=('corr', 'mean'),
            mean_scale_r=('scale_r', 'mean'),
        ).round(4)
        summary.to_csv(OUTPUT_DIR / f"comparison_{date}_summary.csv")
        print(f"摘要已保存: {OUTPUT_DIR / f'comparison_{date}_summary.csv'}")

        all_results[date] = results_df

    # 多日期汇总
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print(f"多日期汇总分析")
        print(f"{'='*60}")

        agg = aggregate_results(all_results)

        # 输出最异常的因子
        for status_filter in ['NEGATIVE_CORR', 'UNCORRELATED']:
            subset = agg[agg['dominant_status'] == status_filter].head(20)
            if len(subset) > 0:
                print(f"\n{status_filter} (跨日期稳定):")
                for _, row in subset.iterrows():
                    print(f"  {row['comm_col']:40s} "
                          f"corr={row['mean_corr']:.4f} "
                          f"scale_r={row['mean_scale_r']:.2f} "
                          f"稳定性={row['status_stability']:.0%}")

    print(f"\n{'='*60}")
    print("验证完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
