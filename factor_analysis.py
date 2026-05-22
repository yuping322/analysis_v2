import pandas as pd
import numpy as np
import os
from pathlib import Path

def analyze_parquet_file(filepath):
    """Analyze a single parquet file and return statistics"""
    df = pd.read_parquet(filepath)
    
    # Identify factor columns (exclude date and symbol)
    factor_cols = [c for c in df.columns if c not in ['date', 'symbol']]
    
    stats = {
        'file': str(filepath),
        'total_rows': len(df),
        'factor_count': len(factor_cols)
    }
    
    col_stats = {}
    for col in factor_cols:
        col_data = df[col]
        total = len(col_data)
        null_count = col_data.isnull().sum()
        null_pct = (null_count / total * 100) if total > 0 else 0
        
        # Inf values - handle non-numeric types
        try:
            if pd.api.types.is_numeric_dtype(col_data):
                inf_count = np.isinf(col_data).sum()
            else:
                inf_count = 0
        except:
            inf_count = 0
        
        # Extreme outliers (> 10 std from mean)
        try:
            numeric_data = pd.to_numeric(col_data, errors='coerce').dropna()
            if len(numeric_data) > 0:
                mean_val = numeric_data.mean()
                std_val = numeric_data.std()
                if std_val > 0 and not np.isnan(std_val):
                    outlier_count = ((numeric_data - mean_val).abs() > 10 * std_val).sum()
                else:
                    outlier_count = 0
            else:
                mean_val = np.nan
                std_val = np.nan
                outlier_count = 0
        except:
            mean_val = np.nan
            std_val = np.nan
            outlier_count = 0
        
        col_stats[col] = {
            'null_count': int(null_count),
            'null_pct': round(null_pct, 2),
            'inf_count': int(inf_count),
            'outlier_count': int(outlier_count),
            'mean': mean_val,
            'std': std_val
        }
    
    stats['columns'] = col_stats
    return stats

def aggregate_by_factor(all_stats):
    """Aggregate statistics across all files by factor name"""
    factor_agg = {}
    
    for file_stats in all_stats:
        for factor_name, col_stats in file_stats['columns'].items():
            if factor_name not in factor_agg:
                factor_agg[factor_name] = {
                    'total_rows': 0,
                    'total_nulls': 0,
                    'total_inf': 0,
                    'total_outliers': 0,
                    'file_count': 0,
                    'means': [],
                    'stds': []
                }
            
            factor_agg[factor_name]['total_rows'] += file_stats['total_rows']
            factor_agg[factor_name]['total_nulls'] += col_stats['null_count']
            factor_agg[factor_name]['total_inf'] += col_stats['inf_count']
            factor_agg[factor_name]['total_outliers'] += col_stats['outlier_count']
            factor_agg[factor_name]['file_count'] += 1
            
            if col_stats['mean'] is not None and not np.isnan(col_stats['mean']):
                factor_agg[factor_name]['means'].append(col_stats['mean'])
            if col_stats['std'] is not None and not np.isnan(col_stats['std']):
                factor_agg[factor_name]['stds'].append(col_stats['std'])
    
    # Calculate aggregated null percentage
    for factor_name in factor_agg:
        agg = factor_agg[factor_name]
        agg['null_pct'] = round(agg['total_nulls'] / agg['total_rows'] * 100, 2) if agg['total_rows'] > 0 else 0
        agg['inf_pct'] = round(agg['total_inf'] / agg['total_rows'] * 100, 2) if agg['total_rows'] > 0 else 0
        agg['outlier_pct'] = round(agg['total_outliers'] / agg['total_rows'] * 100, 2) if agg['total_rows'] > 0 else 0
        agg['avg_mean'] = np.mean(agg['means']) if agg['means'] else np.nan
        agg['avg_std'] = np.mean(agg['stds']) if agg['stds'] else np.nan
    
    return factor_agg

def main():
    base_dir = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/tmp/factors_test')
    
    years = ['2021', '2022']
    all_files = []
    
    for year in years:
        year_dir = base_dir / year
        if year_dir.exists():
            # Find all parquet files
            parquet_files = list(year_dir.rglob('*.parquet'))
            all_files.extend(parquet_files)
            print(f"Found {len(parquet_files)} parquet files in {year}")
    
    print(f"\nTotal files to analyze: {len(all_files)}\n")
    
    # Analyze all files
    all_stats = []
    errors = []
    for i, filepath in enumerate(all_files):
        if (i + 1) % 100 == 0:
            print(f"Processing file {i+1}/{len(all_files)}...")
        try:
            stats = analyze_parquet_file(filepath)
            all_stats.append(stats)
        except Exception as e:
            errors.append((str(filepath), str(e)))
    
    if errors:
        print(f"\nErrors encountered: {len(errors)}")
        for f, e in errors[:5]:
            print(f"  - {f}: {e[:80]}")
    
    # Aggregate by factor
    factor_agg = aggregate_by_factor(all_stats)
    
    # Create summary DataFrame
    summary_data = []
    for factor_name, agg in factor_agg.items():
        summary_data.append({
            'factor': factor_name,
            'total_rows': agg['total_rows'],
            'null_count': agg['total_nulls'],
            'null_pct': agg['null_pct'],
            'inf_count': agg['total_inf'],
            'inf_pct': agg['inf_pct'],
            'outlier_count': agg['total_outliers'],
            'outlier_pct': agg['outlier_pct'],
            'files_with_factor': agg['file_count'],
            'avg_mean': round(agg['avg_mean'], 4) if not np.isnan(agg['avg_mean']) else np.nan,
            'avg_std': round(agg['avg_std'], 4) if not np.isnan(agg['avg_std']) else np.nan
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values('null_pct', ascending=False)
    
    # Print summary
    print("\n" + "="*100)
    print("FACTOR DATA QUALITY ANALYSIS - 2021 & 2022")
    print("="*100)
    print(f"\nTotal files analyzed: {len(all_stats)}")
    print(f"Total factors: {len(factor_agg)}")
    print(f"Total data points: {summary_df['total_rows'].sum():,}")
    
    print("\n" + "-"*100)
    print("TOP 20 FACTORS BY NULL PERCENTAGE (highest null rates first)")
    print("-"*100)
    print(summary_df.head(20).to_string(index=False))
    
    print("\n" + "-"*100)
    print("FACTORS WITH HIGH NULL PERCENTAGE (>50%)")
    print("-"*100)
    high_null = summary_df[summary_df['null_pct'] > 50]
    if len(high_null) > 0:
        print(high_null.to_string(index=False))
    else:
        print("No factors with >50% null values")
    
    print("\n" + "-"*100)
    print("FACTORS WITH INF VALUES")
    print("-"*100)
    has_inf = summary_df[summary_df['inf_count'] > 0]
    if len(has_inf) > 0:
        print(has_inf.to_string(index=False))
    else:
        print("No factors contain inf values")
    
    print("\n" + "-"*100)
    print("TOP 10 FACTORS BY OUTLIER COUNT (values > 10 std from mean)")
    print("-"*100)
    top_outliers = summary_df.nlargest(10, 'outlier_count')
    print(top_outliers.to_string(index=False))
    
    print("\n" + "-"*100)
    print("FACTORS WITH NO NULL VALUES (cleanest factors)")
    print("-"*100)
    no_null = summary_df[summary_df['null_pct'] == 0]
    if len(no_null) > 0:
        print(f"Count: {len(no_null)}")
        print(no_null.head(20).to_string(index=False))
    else:
        print("All factors have some null values")
    
    # Save to CSV
    output_path = '/Users/fengzhi/Downloads/git2/analysis_v2/factor_quality_report.csv'
    summary_df.to_csv(output_path, index=False)
    print(f"\nFull report saved to: {output_path}")
    
    # Print per-year stats
    print("\n" + "="*100)
    print("SUMMARY BY YEAR")
    print("="*100)
    for year in years:
        year_stats = [s for s in all_stats if year in s['file']]
        if year_stats:
            total_rows = sum(s['total_rows'] for s in year_stats)
            print(f"\n{year}: {len(year_stats)} files, {total_rows:,} total rows")

if __name__ == '__main__':
    main()
