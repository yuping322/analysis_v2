"""data_cache 综合分析"""
import pandas as pd
import numpy as np
import os
import sys
import json
from collections import defaultdict

CACHE = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache'

def fmt(n):
    if isinstance(n, float):
        return f"{n:.2%}"
    return str(n)

def analyze_factors():
    """factors/ - parquet 格式, 5年共 939 交易日, 14个因子列"""
    print("=" * 80)
    print("【1】factors/ (Parquet 格式 - 技术指标/估值因子)")
    print("=" * 80)
    
    base = os.path.join(CACHE, 'factors')
    years = sorted(os.listdir(base))
    
    all_stats = []  # per-date stats
    factor_na_total = defaultdict(list)  # factor_name -> list of na_rates
    
    total_dates = 0
    total_rows = 0
    total_cells = 0
    total_na_cells = 0
    
    for yr in years:
        yr_path = os.path.join(base, yr)
        if not os.path.isdir(yr_path):
            continue
        dates = sorted(os.listdir(yr_path))
        print(f"\n--- {yr}年: {len(dates)}个交易日 ---")
        
        # Sample: process all dates for 2026, sample others
        dates_to_process = dates
        if yr in ('2022', '2023', '2024', '2025'):
            dates_to_process = dates
        
        for dt in dates_to_process:
            dpath = os.path.join(yr_path, dt)
            fpath = os.path.join(dpath, 'factors.parquet')
            if not os.path.exists(fpath):
                continue
            try:
                df = pd.read_parquet(fpath)
                if 'date' in df.columns and df['date'].nunique() == 1:
                    pass  # single date per file
                factor_cols = [c for c in df.columns if c not in ('date', 'symbol')]
                n_rows = len(df)
                n_factors = len(factor_cols)
                na_counts = df[factor_cols].isnull().sum()
                na_total = na_counts.sum()
                total_cells_file = n_rows * n_factors
                
                all_stats.append({
                    'date': dt,
                    'year': yr,
                    'rows': n_rows,
                    'n_factors': n_factors,
                    'total_cells': total_cells_file,
                    'na_cells': int(na_total),
                    'na_rate': float(na_total) / total_cells_file if total_cells_file else 0,
                })
                
                total_dates += 1
                total_rows += n_rows
                total_cells += total_cells_file
                total_na_cells += int(na_total)
                
                for col in factor_cols:
                    factor_na_total[col].append(float(df[col].isnull().sum()) / n_rows)
                    
            except Exception as e:
                print(f"  Error {dt}: {e}")
    
    print(f"\n=== 总体统计 ===")
    print(f"交易日总数: {total_dates}")
    print(f"总行数: {total_rows:,}")
    print(f"总因子值: {total_cells:,}")
    print(f"总 NaN 数: {total_na_cells:,}")
    print(f"整体 NaN 率: {total_na_cells/total_cells:.4%}")
    
    # Per-year summary
    print(f"\n=== 逐年 NaN 率 ===")
    yr_summary = defaultdict(lambda: {'dates': 0, 'na': 0, 'total': 0})
    for s in all_stats:
        y = s['year']
        yr_summary[y]['dates'] += 1
        yr_summary[y]['na'] += s['na_cells']
        yr_summary[y]['total'] += s['total_cells']
    for yr in sorted(yr_summary.keys()):
        v = yr_summary[yr]
        print(f"  {yr}: {v['dates']}天, NaN率={v['na']/v['total']:.4%}")
    
    # Per-factor NaN rate across all dates
    print(f"\n=== 各因子列 NaN 率 (全时间段) ===")
    factor_avg = {}
    for col, rates in factor_na_total.items():
        factor_avg[col] = np.mean(rates)
    
    for col, rate in sorted(factor_avg.items(), key=lambda x: -x[1]):
        print(f"  {col:30s}: {rate:.4%}")
    
    # Per-date NaN rate - top 10 worst
    print(f"\n=== NaN 率最高的 10 天 ===")
    worst_dates = sorted(all_stats, key=lambda x: -x['na_rate'])[:10]
    for s in worst_dates:
        print(f"  {s['date']}: NaN率={s['na_rate']:.4%} (NaN={s['na_cells']}/{s['total_cells']})")
    
    # NaN rate trend by month
    print(f"\n=== 按月 NaN 率趋势 ===")
    monthly = defaultdict(lambda: {'na': 0, 'total': 0})
    for s in all_stats:
        m = s['date'][:7]
        monthly[m]['na'] += s['na_cells']
        monthly[m]['total'] += s['total_cells']
    months = sorted(monthly.keys())
    for m in months[-24:]:  # last 2 years
        v = monthly[m]
        print(f"  {m}: NaN率={v['na']/v['total']:.4%} (天数=-)")


def analyze_ai_gen():
    """ai_gen_plugin_data/ - CSV格式, 50个日期, 5类AI因子"""
    print("\n" + "=" * 80)
    print("【2】ai_gen_plugin_data/ (CSV - AI生成因子)")
    print("=" * 80)
    
    base = os.path.join(CACHE, 'ai_gen_plugin_data')
    dates = sorted(os.listdir(base))
    print(f"\n日期总数: {len(dates)}")
    print(f"日期范围: {dates[0]} ~ {dates[-1]}")
    
    # Per file type aggregation
    file_types = ['earnings_gap', 'flow_microstructure', 'forensics', 'regime_lab', 'valuation']
    
    for ft in file_types:
        print(f"\n--- {ft}.csv ---")
        na_stats = defaultdict(list)
        row_counts = []
        
        for dt in dates:
            fpath = os.path.join(base, dt, f"{ft}.csv")
            if not os.path.exists(fpath):
                continue
            try:
                df = pd.read_csv(fpath)
                row_counts.append(len(df))
                for col in df.columns:
                    if col == 'symbol':
                        continue
                    na_stats[col].append(float(df[col].isnull().sum()) / len(df))
            except Exception as e:
                print(f"    Error {dt}: {e}")
        
        if not na_stats:
            print("    (no data)")
            continue
        
        print(f"  有数据的日期数: {len(row_counts)}")
        print(f"  平均行数: {np.mean(row_counts):.0f} (min={min(row_counts)}, max={max(row_counts)})")
        print(f"  列名: {list(na_stats.keys())}")
        print(f"  各列平均NaN率:")
        for col, rates in na_stats.items():
            avg = np.mean(rates)
            bar = "█" * int(avg * 50)
            print(f"    {col:25s}: {avg:.4%} {bar}")


def analyze_ml_daily(sample=True):
    """ml_data/factors/ - CSV格式, 大量列, 每日数据"""
    print("\n" + "=" * 80)
    print("【3】ml_data/factors/ (CSV - ML日频因子, ~270列)")
    print("=" * 80)
    
    base = os.path.join(CACHE, 'ml_data', 'factors')
    
    # Count dates
    total_files = 0
    for yr in ['2024', '2025', '2026']:
        yr_path = os.path.join(base, yr)
        if os.path.isdir(yr_path):
            n = len([f for f in os.listdir(yr_path) if f.endswith('.csv')])
            total_files += n
            print(f"  {yr}: {n}个文件")
    temp_path = os.path.join(base, 'temp')
    if os.path.isdir(temp_path):
        n = len([f for f in os.listdir(temp_path) if f.endswith('.csv')])
        total_files += n
        print(f"  temp: {n}个文件")
    print(f"  总计: {total_files}个文件")
    
    # For NaN analysis, sample files
    if sample:
        print(f"\n  --- 抽样 NaN 分析 (每季度抽样2个文件) ---")
        samples = []
        for yr in ['2024', '2025', '2026']:
            yr_path = os.path.join(base, yr)
            if not os.path.isdir(yr_path):
                continue
            files = sorted([f for f in os.listdir(yr_path) if f.endswith('.csv')])
            if not files:
                continue
            # Pick quarterly samples
            n = len(files)
            for idx in [0, n//4, n//2, 3*n//4, -1]:
                if 0 <= idx < n:
                    samples.append(os.path.join(yr_path, files[idx]))
        
        all_factor_na = defaultdict(list)
        for fpath in samples:
            try:
                df = pd.read_csv(fpath, nrows=None)
                # Drop identifier columns for NaN analysis
                id_cols = {'instrument', 'trade_date', 'stock_id', 'stock_name', 'date'}
                factor_cols = [c for c in df.columns if c not in id_cols]
                fname = os.path.basename(fpath)
                n_rows = len(df)
                for col in factor_cols:
                    na_rate = float(df[col].isnull().sum()) / n_rows
                    all_factor_na[col].append(na_rate)
            except Exception as e:
                print(f"    Error {fpath}: {e}")
        
        if all_factor_na:
            factor_avg = {}
            for col, rates in all_factor_na.items():
                factor_avg[col] = np.mean(rates)
            
            n_cols = len(factor_avg)
            n_na_gt_50 = sum(1 for v in factor_avg.values() if v > 0.5)
            n_na_gt_90 = sum(1 for v in factor_avg.values() if v > 0.9)
            print(f"  因子列总数: {n_cols}")
            print(f"  NaN率>50%: {n_na_gt_50}列 ({n_na_gt_50/n_cols:.1%})")
            print(f"  NaN率>90%: {n_na_gt_90}列 ({n_na_gt_90/n_cols:.1%})")
            print(f"  平均NaN率: {np.mean(list(factor_avg.values())):.4%}")
            print(f"  中位数NaN率: {np.median(list(factor_avg.values())):.4%}")
            
            print(f"\n  Top-10 高 NaN 因子:")
            for col, rate in sorted(factor_avg.items(), key=lambda x: -x[1])[:10]:
                print(f"    {col:40s}: {rate:.4%}")
            
            print(f"\n  Top-10 低 NaN (最完整) 因子:")
            for col, rate in sorted(factor_avg.items(), key=lambda x: x[1])[:10]:
                print(f"    {col:40s}: {rate:.4%}")


def analyze_ml_weekly():
    """ml_data/factors_weekly/ - CSV格式, 周频数据"""
    print("\n" + "=" * 80)
    print("【4】ml_data/factors_weekly/ (CSV - ML周频因子, ~270列)")
    print("=" * 80)
    
    base = os.path.join(CACHE, 'ml_data', 'factors_weekly')
    files = sorted([f for f in os.listdir(base) if f.endswith('.csv') and f != 'temp'])
    print(f"  文件总数: {len(files)}")
    if files:
        print(f"  日期范围: {files[0][8:16]} ~ {files[-1][8:16]}")
    
    # Sample analysis: every 10th file
    print(f"\n  --- 抽样 NaN 分析 (每隔10个文件取1个) ---")
    samples = [files[i] for i in range(0, len(files), max(1, len(files)//12))]
    
    all_factor_na = defaultdict(list)
    for fname in samples:
        fpath = os.path.join(base, fname)
        try:
            df = pd.read_csv(fpath, nrows=None)
            id_cols = {'stock_id', 'stock_name', 'date'}
            factor_cols = [c for c in df.columns if c not in id_cols]
            n_rows = len(df)
            for col in factor_cols:
                na_rate = float(df[col].isnull().sum()) / n_rows
                all_factor_na[col].append(na_rate)
        except Exception as e:
            print(f"    Error {fname}: {e}")
    
    if all_factor_na:
        factor_avg = {}
        for col, rates in all_factor_na.items():
            factor_avg[col] = np.mean(rates)
        
        n_cols = len(factor_avg)
        n_na_gt_50 = sum(1 for v in factor_avg.values() if v > 0.5)
        n_na_gt_90 = sum(1 for v in factor_avg.values() if v > 0.9)
        print(f"  因子列总数: {n_cols}")
        print(f"  NaN率>50%: {n_na_gt_50}列 ({n_na_gt_50/n_cols:.1%})")
        print(f"  NaN率>90%: {n_na_gt_90}列 ({n_na_gt_90/n_cols:.1%})")
        mean_na = np.mean(list(factor_avg.values()))
        median_na = np.median(list(factor_avg.values()))
        print(f"  平均NaN率: {mean_na:.4%}")
        print(f"  中位数NaN率: {median_na:.4%}")
        
        print(f"\n  Top-10 高 NaN 因子:")
        for col, rate in sorted(factor_avg.items(), key=lambda x: -x[1])[:10]:
            print(f"    {col:40s}: {rate:.4%}")
        
        print(f"\n  Top-10 低 NaN (最完整) 因子:")
        for col, rate in sorted(factor_avg.items(), key=lambda x: x[1])[:10]:
            print(f"    {col:40s}: {rate:.4%}")


if __name__ == '__main__':
    analyze_factors()
    analyze_ai_gen()
    analyze_ml_daily(sample=True)
    analyze_ml_weekly()
    print("\n" + "=" * 80)
    print("分析完成")
    print("=" * 80)
