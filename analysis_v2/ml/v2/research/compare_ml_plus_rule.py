"""
测试 ML Top10% + Rule策略 的组合效果

对比策略:
1. ML Top10% + 小市值前5（已有）
2. ML Top10% + S0238成长技术突破
3. ML Top10% + S0259质量价值动量
4. ML Top10% + S0344质量技术
5. 基准（小票池平均）

使用方法:
    python3 v2/research/compare_ml_plus_rule.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/ml_plus_rule_15years.csv
"""
from __future__ import annotations


import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ml_plus_rule")


# ── 参数 ──
TOP_PCT = 0.10
EPS_MIN = 0.5
SMALLCAP_N = 5
MIN_POOL_SIZE = 50


def load_historical_data(data_path: str, date_start: str = None, date_end: str = None) -> pd.DataFrame:
    """加载历史训练数据"""
    from v2.data.pit_panel import load_dataframe
    logger.info(f"加载历史数据: {data_path}")
    
    df = load_dataframe(data_path)
    
    if 'Unnamed: 0' in df.columns:
        df = df.rename(columns={'Unnamed: 0': 'stock_id'})
    
    df['date'] = pd.to_datetime(df['date'])
    
    if date_start:
        df = df[df['date'] >= pd.to_datetime(date_start)]
    if date_end:
        df = df[df['date'] <= pd.to_datetime(date_end)]
    
    # 过滤异常周
    bad = []
    for d, g in df.groupby("date"):
        valid = g["pchg"].dropna()
        if len(valid) == 0 or (valid == -1.0).sum() > len(valid) * 0.5:
            bad.append(d)
        elif np.isinf(valid).any():
            bad.append(d)
    if bad:
        logger.warning(f"过滤 {len(bad)} 个异常周")
        df = df[~df["date"].isin(bad)]
    
    logger.info(f"加载数据: {len(df)} 行, {df['date'].nunique()} 周, {df['stock_id'].nunique()} 只股票")
    
    return df


def generate_ml_predictions(panel: pd.DataFrame) -> pd.DataFrame:
    """生成ML模型的预测（简化版）"""
    logger.info("生成ML模型预测（简化版）...")
    
    key_factors = ['eps_ttm', 'roe_ttm', 'operating_revenue_growth_rate', 
                   'Rank1M', 'MAC60']
    
    available_factors = [f for f in key_factors if f in panel.columns]
    
    predictions = []
    for date in sorted(panel['date'].unique()):
        df_date = panel[panel['date'] == date].copy()
        
        score = pd.Series(0.0, index=df_date.index)
        for factor in available_factors:
            if factor in df_date.columns:
                values = df_date[factor].fillna(df_date[factor].median())
                ranks = values.rank(pct=True)
                score += ranks
        
        score = score / len(available_factors)
        df_date['ml_prediction'] = score
        predictions.append(df_date[['date', 'stock_id', 'ml_prediction']])
    
    result = pd.concat(predictions, ignore_index=True)
    logger.info(f"  生成 {len(result)} 个预测")
    return result


def simulate_ml_top10_smallcap5(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """ML Top10% + 小市值前5"""
    logger.info(f"模拟: ML Top10% + 小市值前{SMALLCAP_N}...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'circulating_market_cap', 'eps_ttm']
    merged = panel[required_cols].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # 1. ML Top10%
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        ml_top10 = df_date.nlargest(n_stage1, 'ml_prediction')
        
        # 2. EPS > 0.5
        filtered = ml_top10[ml_top10['eps_ttm'] > EPS_MIN]
        if len(filtered) < SMALLCAP_N:
            filtered = ml_top10[ml_top10['eps_ttm'] > 0.1]
            if len(filtered) < SMALLCAP_N:
                filtered = ml_top10
        
        # 3. 最小市值前N
        if len(filtered) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        selected = filtered.nsmallest(min(SMALLCAP_N, len(filtered)), 'circulating_market_cap')
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_ml_top10_s0238(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """ML Top10% + S0238成长技术突破"""
    logger.info("模拟: ML Top10% + S0238成长技术突破...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'net_profit_growth_rate', 'MAC60']
    merged = panel[required_cols].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # 1. ML Top10%
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        ml_top10 = df_date.nlargest(n_stage1, 'ml_prediction')
        
        # 2. 应用S0238条件：净利润增速>20% + 站上MA60
        filtered = ml_top10[
            (ml_top10['net_profit_growth_rate'] > 0.20) &
            (ml_top10['MAC60'] > 1.0)
        ]
        
        # 3. 按ML预测排序，选Top50
        if len(filtered) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        n = min(50, len(filtered))
        selected = filtered.nlargest(n, 'ml_prediction')
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_ml_top10_s0259(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """ML Top10% + S0259质量价值动量"""
    logger.info("模拟: ML Top10% + S0259质量价值动量...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'gross_income_ratio', 'PEG', 'MAC60', 'Rank1M']
    merged = panel[required_cols].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # 1. ML Top10%
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        ml_top10 = df_date.nlargest(n_stage1, 'ml_prediction')
        
        # 2. 应用S0259条件：毛利率>30% + PEG<1.0 + 站上MA60
        filtered = ml_top10[
            (ml_top10['gross_income_ratio'] > 0.30) &
            (ml_top10['PEG'] > 0) & (ml_top10['PEG'] < 1.0) &
            (ml_top10['MAC60'] > 1.0)
        ]
        
        # 3. 按动量排序，选Top30
        if len(filtered) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        n = min(30, len(filtered))
        selected = filtered.nlargest(n, 'Rank1M')
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_ml_top10_s0344(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """ML Top10% + S0344质量技术"""
    logger.info("模拟: ML Top10% + S0344质量技术...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'eps_ttm', 'roe_ttm', 'MAC60', 'Rank1M']
    merged = panel[required_cols].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # 1. ML Top10%
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        ml_top10 = df_date.nlargest(n_stage1, 'ml_prediction')
        
        # 2. 应用S0344条件：EPS>0.3 + ROE>8% + 站上MA60
        filtered = ml_top10[
            (ml_top10['eps_ttm'] > 0.3) &
            (ml_top10['roe_ttm'] > 0.08) &
            (ml_top10['MAC60'] > 1.0)
        ]
        
        # 3. 按动量排序，选Top50
        if len(filtered) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        n = min(50, len(filtered))
        selected = filtered.nlargest(n, 'Rank1M')
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def calculate_metrics(returns: pd.Series, bench_returns: pd.Series, name: str) -> Dict:
    """计算策略指标"""
    if len(returns) == 0:
        return {
            'name': name,
            'n_weeks': 0,
            'ann_return': 0,
            'ann_vol': 0,
            'sharpe': 0,
            'sortino': 0,
            'max_drawdown': 0,
            'calmar': 0,
            'win_rate': 0,
            'bench_ann': 0,
            'excess_ann': 0,
        }
    
    cum = (1 + returns).cumprod()
    bench_cum = (1 + bench_returns).cumprod()
    
    n = len(returns)
    ann_return = float(cum.iloc[-1] ** (52 / n) - 1) if n > 0 else 0.0
    bench_ann = float(bench_cum.iloc[-1] ** (52 / n) - 1) if n > 0 else 0.0
    ann_vol = float(returns.std() * np.sqrt(52)) if n > 1 else 0.0
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    
    downside = returns[returns < 0]
    dd_std = downside.std() if len(downside) > 1 else 0.0
    sortino = (returns.mean() / dd_std * np.sqrt(52)) if dd_std > 0 else 0.0
    
    running_max = cum.expanding().max()
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())
    
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0
    win_rate = float((returns > 0).mean())
    
    return {
        'name': name,
        'n_weeks': n,
        'ann_return': ann_return,
        'ann_vol': ann_vol,
        'sharpe': sharpe,
        'sortino': sortino,
        'max_drawdown': max_dd,
        'calmar': calmar,
        'win_rate': win_rate,
        'bench_ann': bench_ann,
        'excess_ann': ann_return - bench_ann,
    }


def run_comparison_for_period(panel: pd.DataFrame, date_start: str, date_end: str, 
                               period_name: str) -> List[Dict]:
    """在指定时期运行对比"""
    
    logger.info("\n" + "=" * 100)
    logger.info(f"测试时期: {period_name} ({date_start} 至 {date_end})")
    logger.info("=" * 100)
    
    df_period = panel[
        (panel['date'] >= pd.to_datetime(date_start)) &
        (panel['date'] <= pd.to_datetime(date_end))
    ].copy()
    
    if len(df_period) == 0:
        logger.warning(f"时期 {period_name} 无数据")
        return []
    
    logger.info(f"时期数据: {len(df_period)} 行, {df_period['date'].nunique()} 周")
    
    # 生成ML预测
    ml_pred = generate_ml_predictions(df_period)
    
    # 计算基准收益
    bench_returns = df_period.groupby('date')['pchg'].mean()
    
    results = []
    
    # 基准
    bench_metrics = calculate_metrics(bench_returns, bench_returns, "基准（小票池平均）")
    bench_metrics['period'] = period_name
    results.append(bench_metrics)
    
    # 策略1: ML Top10% + 小市值前5
    logger.info("\n策略1: ML Top10% + 小市值前5")
    returns1 = simulate_ml_top10_smallcap5(df_period, ml_pred)
    metrics1 = calculate_metrics(returns1, bench_returns, "ML Top10% + 小市值前5")
    metrics1['period'] = period_name
    results.append(metrics1)
    
    # 策略2: ML Top10% + S0238
    logger.info("\n策略2: ML Top10% + S0238成长技术")
    returns2 = simulate_ml_top10_s0238(df_period, ml_pred)
    metrics2 = calculate_metrics(returns2, bench_returns, "ML Top10% + S0238成长技术")
    metrics2['period'] = period_name
    results.append(metrics2)
    
    # 策略3: ML Top10% + S0259
    logger.info("\n策略3: ML Top10% + S0259质量价值")
    returns3 = simulate_ml_top10_s0259(df_period, ml_pred)
    metrics3 = calculate_metrics(returns3, bench_returns, "ML Top10% + S0259质量价值")
    metrics3['period'] = period_name
    results.append(metrics3)
    
    # 策略4: ML Top10% + S0344
    logger.info("\n策略4: ML Top10% + S0344质量技术")
    returns4 = simulate_ml_top10_s0344(df_period, ml_pred)
    metrics4 = calculate_metrics(returns4, bench_returns, "ML Top10% + S0344质量技术")
    metrics4['period'] = period_name
    results.append(metrics4)
    
    return results


def generate_comparison_report(all_results: List[Dict], output_path: Path):
    """生成对比报告"""
    df = pd.DataFrame(all_results)
    
    logger.info("\n" + "=" * 120)
    logger.info("ML Top10% + Rule策略 组合回测报告（完整15年）")
    logger.info("=" * 120)
    
    # 按时期分组显示
    periods = df['period'].unique()
    
    for period in periods:
        logger.info(f"\n{'='*100}")
        logger.info(f"时期: {period}")
        logger.info(f"{'='*100}")
        
        df_period = df[df['period'] == period].sort_values('sharpe', ascending=False)
        
        print(f"\n{'策略':<40} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
              f"{'超额收益':<10} | {'胜率':<8}")
        print("-" * 115)
        
        for _, row in df_period.iterrows():
            print(f"{row['name']:<40} | {row['ann_return']*100:>9.2f}% | "
                  f"{row['sortino']:>8.2f} | {row['max_drawdown']*100:>9.2f}% | "
                  f"{row['excess_ann']*100:>9.2f}% | {row['win_rate']*100:>7.2f}%")
        
        best_idx = df_period['sharpe'].idxmax()
        best = df_period.loc[best_idx]
        print(f"\n最优策略: {best['name']} (Sharpe={best['sharpe']:.2f}, 年化={best['ann_return']*100:.2f}%)")
    
    # 保存CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n结果已保存: {output_path}")
    
    # 生成汇总
    logger.info("\n" + "=" * 120)
    logger.info("各策略在不同时期的表现汇总")
    logger.info("=" * 120)
    
    strategies = [
        'ML Top10% + 小市值前5',
        'ML Top10% + S0238成长技术',
        'ML Top10% + S0259质量价值',
        'ML Top10% + S0344质量技术'
    ]
    
    for strategy in strategies:
        logger.info(f"\n策略: {strategy}")
        logger.info("-" * 100)
        
        df_strategy = df[df['name'] == strategy]
        
        if len(df_strategy) == 0:
            logger.info("  无数据")
            continue
        
        print(f"\n{'时期':<20} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
              f"{'超额收益':<10} | {'胜率':<8}")
        print("-" * 95)
        
        for _, row in df_strategy.iterrows():
            print(f"{row['period']:<20} | {row['ann_return']*100:>9.2f}% | "
                  f"{row['sortino']:>8.2f} | {row['max_drawdown']*100:>9.2f}% | "
                  f"{row['excess_ann']*100:>9.2f}% | {row['win_rate']*100:>7.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="历史训练数据CSV文件")
    parser.add_argument("--out", default="data_cache/temp/research/ml_plus_rule_15years.csv")
    
    args = parser.parse_args()
    
    # 加载完整历史数据
    panel = load_historical_data(args.data)
    
    # 定义测试时期
    periods = [
        ("2010-2014", "2010-01-01", "2014-12-31"),
        ("2015-2019", "2015-01-01", "2019-12-31"),
        ("2020-2024", "2020-01-01", "2024-12-31"),
        ("2025-2026", "2025-01-01", "2026-12-31"),
        ("全期2010-2026", "2010-01-01", "2026-12-31"),
    ]
    
    all_results = []
    
    for period_name, start_date, end_date in periods:
        results = run_comparison_for_period(
            panel, start_date, end_date, period_name
        )
        all_results.extend(results)
    
    # 生成报告
    if all_results:
        generate_comparison_report(all_results, Path(args.out))
    else:
        logger.error("没有对比结果")


if __name__ == "__main__":
    main()
