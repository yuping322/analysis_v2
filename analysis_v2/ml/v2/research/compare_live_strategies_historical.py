"""
使用历史训练数据对比线上策略（完整15年回测）

对比九种策略:
1. ML+10%市值过滤+50: Top10%预测值 → EPS>0.5 → 按预测值Top50
2. ML+10%市值过滤+小市值前5: Top10%预测值 → EPS>0.5 → 最小市值前5
3. ML+10%市值过滤+小市值前10: Top10%预测值 → 最小市值前10 (新增，最稳定策略)
4. 基准（小票池平均）
5. ML+Rule交集
6. 简单规则-最小市值前5: 永远只买流通市值最小的5支股票
7. 简单规则-最小市值前10: 永远只买流通市值最小的10支股票
8. 简单规则-最小市值前30: 永远只买流通市值最小的30支股票
9. 简单规则-最小市值前50: 永远只买流通市值最小的50支股票

使用方法:
    python3 v2/research/compare_live_strategies_historical.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/live_strategies_historical_15years.csv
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

from v2.rule_library import (
    Strategy,
    load_aliases,
    load_base_filters,
)
from v2.rule_library.schema import Rule
from v2.rule_library.engine import apply_strategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("compare_live_historical")


# ── 线上策略参数 ──
TOP_PCT = 0.10          # 第一阶段：预测值前 10%
EPS_MIN = 0.5           # EPS 过滤阈值
SMALLCAP_N = 5          # 策略 A：最小市值取 N 支
SMALLCAP_10 = 10        # 策略 C：最小市值取 10 支（新增，最稳定策略）
PRED_N = 50             # 策略 B：按预测值取 N 支
MIN_POOL_SIZE = 50      # 第一阶段最少保留支数


def load_historical_data(data_path: str, date_start: str = None, date_end: str = None) -> pd.DataFrame:
    """加载历史训练数据"""
    from v2.data.pit_panel import load_dataframe
    logger.info(f"加载历史数据: {data_path}")
    
    df = load_dataframe(data_path)
    
    # 重命名列
    if 'Unnamed: 0' in df.columns:
        df = df.rename(columns={'Unnamed: 0': 'stock_id'})
    
    # 转换日期
    df['date'] = pd.to_datetime(df['date'])
    
    # 过滤日期范围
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
    logger.info(f"日期范围: {df['date'].min()} 至 {df['date'].max()}")
    
    return df


def generate_ml_predictions(panel: pd.DataFrame) -> pd.DataFrame:
    """
    生成ML模型的预测（简化版）
    使用几个关键因子的加权
    """
    logger.info("生成ML模型预测（简化版）...")
    
    # 使用几个关键因子的加权
    key_factors = ['eps_ttm', 'roe_ttm', 'operating_revenue_growth_rate', 
                   'Rank1M', 'MAC60']
    
    available_factors = [f for f in key_factors if f in panel.columns]
    
    if not available_factors:
        logger.error("缺少关键因子，无法生成ML预测")
        return pd.DataFrame()
    
    # 标准化因子
    predictions = []
    for date in sorted(panel['date'].unique()):
        df_date = panel[panel['date'] == date].copy()
        
        # 对每个因子标准化
        score = pd.Series(0.0, index=df_date.index)
        for factor in available_factors:
            if factor in df_date.columns:
                values = df_date[factor].fillna(df_date[factor].median())
                # 排名标准化
                ranks = values.rank(pct=True)
                score += ranks
        
        score = score / len(available_factors)
        
        df_date['ml_prediction'] = score
        predictions.append(df_date[['date', 'stock_id', 'ml_prediction']])
    
    result = pd.concat(predictions, ignore_index=True)
    logger.info(f"  生成 {len(result)} 个预测")
    return result


def simulate_strategy_c_smallcap10(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """
    策略C（新增，最稳定策略）：
    Top10%预测值 → 最小市值前10（无EPS过滤）
    
    这是经过15年验证的最稳定策略：
    - 稳定性评分: 4.0510 (最高)
    - 15年年化: 22.68%
    - 100%一致性 (4/4期正收益)
    - 熊市表现最好 (7.88%年化)
    """
    logger.info(f"模拟策略C: Top10% → 最小市值前{SMALLCAP_10}（无EPS过滤）...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'circulating_market_cap']
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        logger.error(f"缺少字段: {missing}")
        return pd.Series()
    
    merged = panel[required_cols].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # 1. Top10%预测值
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        stage1 = df_date.nlargest(n_stage1, 'ml_prediction')
        
        # 2. 最小市值前10（无EPS过滤）
        if len(stage1) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        selected = stage1.nsmallest(min(SMALLCAP_10, len(stage1)), 'circulating_market_cap')
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_strategy_a_smallcap5(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """
    策略A（线上实际使用）：
    Top10%预测值 → EPS>0.5 → 最小市值前5
    """
    logger.info(f"模拟策略A: Top10% → EPS>{EPS_MIN} → 最小市值前{SMALLCAP_N}...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'circulating_market_cap', 'eps_ttm']
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        logger.error(f"缺少字段: {missing}")
        return pd.Series()
    
    merged = panel[required_cols].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # 1. Top10%预测值
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        stage1 = df_date.nlargest(n_stage1, 'ml_prediction')
        
        # 2. EPS > 0.5
        stage2 = stage1[stage1['eps_ttm'] > EPS_MIN]
        
        if len(stage2) < SMALLCAP_N:
            # 降低EPS阈值
            stage2 = stage1[stage1['eps_ttm'] > 0.1]
            if len(stage2) < SMALLCAP_N:
                stage2 = stage1
        
        # 3. 最小市值前N
        if len(stage2) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        selected = stage2.nsmallest(min(SMALLCAP_N, len(stage2)), 'circulating_market_cap')
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_strategy_b_pred50(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """
    策略B（线上实际使用）：
    Top10%预测值 → EPS>0.5 → 按预测值Top50
    """
    logger.info(f"模拟策略B: Top10% → EPS>{EPS_MIN} → 按预测值Top{PRED_N}...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'circulating_market_cap', 'eps_ttm']
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        logger.error(f"缺少字段: {missing}")
        return pd.Series()
    
    merged = panel[required_cols].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # 1. Top10%预测值
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        stage1 = df_date.nlargest(n_stage1, 'ml_prediction')
        
        # 2. EPS > 0.5
        stage2 = stage1[stage1['eps_ttm'] > EPS_MIN]
        
        if len(stage2) < PRED_N:
            # 降低EPS阈值
            stage2 = stage1[stage1['eps_ttm'] > 0.1]
            if len(stage2) < PRED_N:
                stage2 = stage1
        
        # 3. 按预测值Top N
        if len(stage2) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        n = min(PRED_N, len(stage2))
        selected = stage2.nlargest(n, 'ml_prediction')
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_ml_rule_intersection(panel: pd.DataFrame, ml_pred: pd.DataFrame, 
                                   strategy: Strategy, n_stocks: int = 50) -> pd.Series:
    """ML + Rule 交集策略"""
    logger.info("模拟ML + Rule交集策略...")
    
    merged = panel.merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    holdings = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        
        # ML选出的Top-100
        ml_top = set(df_date.nlargest(100, 'ml_prediction')['stock_id'])
        
        # Rule选出的股票
        try:
            rule_selected = apply_strategy(df_date, strategy)
            rule_stocks = set(rule_selected['stock_id']) if len(rule_selected) > 0 else set()
        except Exception:
            rule_stocks = set()
        
        # 取交集
        intersection = ml_top & rule_stocks
        
        if len(intersection) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        # 从交集中按ML预测选Top-N
        df_intersection = df_date[df_date['stock_id'].isin(intersection)]
        if len(df_intersection) <= n_stocks:
            ret = df_intersection['pchg'].mean()
            returns.append(ret)
            holdings.append(len(df_intersection))
        else:
            top_n = df_intersection.nlargest(n_stocks, 'ml_prediction')
            ret = top_n['pchg'].mean()
            returns.append(ret)
            holdings.append(len(top_n))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_simple_smallcap_rule(panel: pd.DataFrame, n_stocks: int = 5) -> pd.Series:
    """
    简单规则策略：永远只买流通市值最小的N支股票
    
    这是最简单的策略，不使用任何ML预测或其他因子，
    每周只选择流通市值最小的N支股票。
    
    Args:
        panel: 包含股票数据的DataFrame
        n_stocks: 选择的股票数量
    
    Returns:
        每周收益率的Series
    """
    logger.info(f"模拟简单规则策略: 永远只买最小市值前{n_stocks}...")
    
    required_cols = ['date', 'stock_id', 'pchg', 'circulating_market_cap']
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        logger.error(f"缺少字段: {missing}")
        return pd.Series()
    
    returns = []
    holdings = []
    
    for date in sorted(panel['date'].unique()):
        df_date = panel[panel['date'] == date]
        
        # 过滤掉市值为空或异常的股票
        df_valid = df_date[
            (df_date['circulating_market_cap'].notna()) & 
            (df_date['circulating_market_cap'] > 0)
        ]
        
        if len(df_valid) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue
        
        # 选择最小市值的N支股票
        selected = df_valid.nsmallest(min(n_stocks, len(df_valid)), 'circulating_market_cap')
        
        # 计算平均收益
        ret = selected['pchg'].mean()
        returns.append(ret)
        holdings.append(len(selected))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    logger.info(f"  总周数: {len(returns)}")
    
    return pd.Series(returns, index=sorted(panel['date'].unique()))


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
    
    # Sortino
    downside = returns[returns < 0]
    dd_std = downside.std() if len(downside) > 1 else 0.0
    sortino = (returns.mean() / dd_std * np.sqrt(52)) if dd_std > 0 else 0.0
    
    # 最大回撤
    running_max = cum.expanding().max()
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())
    
    # Calmar
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0
    
    # 胜率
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
    
    # 过滤时期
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
    
    # 策略1: ML+10%市值过滤+50
    logger.info("\n策略1: ML+10%市值过滤+50")
    strategy_b_returns = simulate_strategy_b_pred50(df_period, ml_pred)
    strategy_b_metrics = calculate_metrics(strategy_b_returns, bench_returns, "ML+10%市值过滤+50")
    strategy_b_metrics['period'] = period_name
    
    # 策略2: ML+10%市值过滤+小市值前5
    logger.info("\n策略2: ML+10%市值过滤+小市值前5")
    strategy_a_returns = simulate_strategy_a_smallcap5(df_period, ml_pred)
    strategy_a_metrics = calculate_metrics(strategy_a_returns, bench_returns, "ML+10%市值过滤+小市值前5")
    strategy_a_metrics['period'] = period_name
    
    # 策略3: ML+10%市值过滤+小市值前10（新增，最稳定策略）
    logger.info("\n策略3: ML+10%市值过滤+小市值前10（最稳定策略）")
    strategy_c_returns = simulate_strategy_c_smallcap10(df_period, ml_pred)
    strategy_c_metrics = calculate_metrics(strategy_c_returns, bench_returns, "ML+10%市值过滤+小市值前10")
    strategy_c_metrics['period'] = period_name
    
    # 策略4: ML + Rule交集
    logger.info("\n策略4: ML + Rule交集")
    aliases = load_aliases(_HERE.parent / "rule_library/configs/column_aliases.yaml")
    base = load_base_filters(_HERE.parent / "rule_library/configs/small_cap_base.yaml", aliases)
    
    s0259 = Strategy(
        name="Rule_S0259",
        hard_filters=base,
        soft_filters=[
            Rule(op="gt", column="gross_income_ratio", params={"value": 0.30}),
            Rule(op="between", column="PEG", params={"low": 0, "high": 1.0}),
            Rule(op="gt", column="MAC60", params={"value": 1.0}),
        ],
        sort_by=Rule(op="sort", column="Rank1M", params={"ascending": False}),
        n_stocks=30,
        rebalance_weeks=1,
    )
    
    intersection_returns = simulate_ml_rule_intersection(df_period, ml_pred, s0259, 50)
    if intersection_returns is None or len(intersection_returns) == 0:
        logger.warning(f"ML+Rule交集策略在{period_name}无有效收益数据")
        intersection_metrics = {
            'name': 'ML+Rule交集',
            'period': period_name,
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
    else:
        intersection_metrics = calculate_metrics(intersection_returns, bench_returns, "ML+Rule交集")
        intersection_metrics['period'] = period_name
    
    # 策略5: 简单规则-最小市值前5
    logger.info("\n策略5: 简单规则-最小市值前5")
    simple_5_returns = simulate_simple_smallcap_rule(df_period, n_stocks=5)
    simple_5_metrics = calculate_metrics(simple_5_returns, bench_returns, "简单规则-最小市值前5")
    simple_5_metrics['period'] = period_name
    
    # 策略6: 简单规则-最小市值前10
    logger.info("\n策略6: 简单规则-最小市值前10")
    simple_10_returns = simulate_simple_smallcap_rule(df_period, n_stocks=10)
    simple_10_metrics = calculate_metrics(simple_10_returns, bench_returns, "简单规则-最小市值前10")
    simple_10_metrics['period'] = period_name
    
    # 策略7: 简单规则-最小市值前30
    logger.info("\n策略7: 简单规则-最小市值前30")
    simple_30_returns = simulate_simple_smallcap_rule(df_period, n_stocks=30)
    simple_30_metrics = calculate_metrics(simple_30_returns, bench_returns, "简单规则-最小市值前30")
    simple_30_metrics['period'] = period_name
    
    # 策略8: 简单规则-最小市值前50
    logger.info("\n策略8: 简单规则-最小市值前50")
    simple_50_returns = simulate_simple_smallcap_rule(df_period, n_stocks=50)
    simple_50_metrics = calculate_metrics(simple_50_returns, bench_returns, "简单规则-最小市值前50")
    simple_50_metrics['period'] = period_name
    
    # 基准
    bench_metrics = calculate_metrics(bench_returns, bench_returns, "基准（小票池平均）")
    bench_metrics['period'] = period_name
    
    return [
        bench_metrics,
        strategy_b_metrics,
        strategy_a_metrics,
        strategy_c_metrics,
        intersection_metrics,
        simple_5_metrics,
        simple_10_metrics,
        simple_30_metrics,
        simple_50_metrics,
    ]


def generate_comparison_report(all_results: List[Dict], output_path: Path):
    """生成对比报告"""
    df = pd.DataFrame(all_results)
    
    logger.info("\n" + "=" * 120)
    logger.info("线上策略历史回测报告（完整15年）")
    logger.info("=" * 120)
    
    # 按时期分组显示
    periods = df['period'].unique()
    
    for period in periods:
        logger.info(f"\n{'='*100}")
        logger.info(f"时期: {period}")
        logger.info(f"{'='*100}")
        
        df_period = df[df['period'] == period]
        
        print(f"\n{'策略':<35} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
              f"{'超额收益':<10} | {'胜率':<8}")
        print("-" * 110)
        
        for _, row in df_period.iterrows():
            print(f"{row['name']:<35} | {row['ann_return']*100:>9.2f}% | "
                  f"{row['sortino']:>8.2f} | {row['max_drawdown']*100:>9.2f}% | "
                  f"{row['excess_ann']*100:>9.2f}% | {row['win_rate']*100:>7.2f}%")
        
        # 找出最优策略
        best_idx = df_period['sharpe'].idxmax()
        best = df_period.loc[best_idx]
        print(f"\n最优策略: {best['name']} (Sharpe={best['sharpe']:.2f}, 年化={best['ann_return']*100:.2f}%)")
    
    # 保存CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n结果已保存: {output_path}")
    
    # 生成汇总表
    logger.info("\n" + "=" * 120)
    logger.info("各策略在不同时期的表现汇总")
    logger.info("=" * 120)
    
    strategies = [
        'ML+10%市值过滤+50', 
        'ML+10%市值过滤+小市值前5', 
        'ML+10%市值过滤+小市值前10', 
        'ML+Rule交集',
        '简单规则-最小市值前5',
        '简单规则-最小市值前10',
        '简单规则-最小市值前30',
        '简单规则-最小市值前50',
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
        
        # 计算平均表现
        if len(df_strategy) > 1:
            avg_return = df_strategy['ann_return'].mean()
            avg_sortino = df_strategy['sortino'].mean()
            avg_mdd = df_strategy['max_drawdown'].mean()
            
            print("-" * 95)
            print(f"{'平均':<20} | {avg_return*100:>9.2f}% | {avg_sortino:>8.2f} | "
                  f"{avg_mdd*100:>9.2f}% |")
    
    # 保存详细报告
    report_path = output_path.parent / (output_path.stem + '_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 120 + "\n")
        f.write("线上策略历史回测报告（完整15年）\n")
        f.write("=" * 120 + "\n\n")
        
        for period in periods:
            f.write(f"\n时期: {period}\n")
            f.write("-" * 100 + "\n")
            df_period = df[df['period'] == period]
            f.write(df_period.to_string(index=False))
            f.write("\n\n")
        
        f.write("\n" + "=" * 120 + "\n")
        f.write("各策略在不同时期的表现汇总\n")
        f.write("=" * 120 + "\n\n")
        
        for strategy in strategies:
            f.write(f"\n策略: {strategy}\n")
            f.write("-" * 100 + "\n")
            df_strategy = df[df['name'] == strategy]
            if len(df_strategy) > 0:
                f.write(df_strategy[['period', 'ann_return', 'sortino', 'max_drawdown', 
                                     'excess_ann', 'win_rate']].to_string(index=False))
            else:
                f.write("  无数据")
            f.write("\n\n")
    
    logger.info(f"详细报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="历史训练数据CSV文件")
    parser.add_argument("--out", default="data_cache/temp/research/live_strategies_historical_15years.csv")
    
    args = parser.parse_args()
    
    # 加载完整历史数据
    panel = load_historical_data(args.data)
    
    # 定义测试时期（每5年一个时期，加上全期）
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
