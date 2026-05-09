"""
对比所有Top Rule策略 + 线上ML策略（完整15年回测）

对比策略:
1. ML+10%市值过滤+50
2. ML+10%市值过滤+小市值前5
3. Rule_S0259_质量价值动量
4. Rule_S0238_成长技术突破
5. Rule_S0344_质量技术
6. Rule_S0127_小市值成长
7. Rule_戴维斯双击
8. 基准（小票池平均）

使用方法:
    python3 v2/research/compare_all_rule_strategies.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/all_strategies_15years.csv
"""
from __future__ import annotations


import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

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
logger = logging.getLogger("compare_all_rules")


# ── 线上策略参数 ──
TOP_PCT = 0.10
EPS_MIN = 0.5
SMALLCAP_N = 5
PRED_N = 50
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
    logger.info(f"日期范围: {df['date'].min()} 至 {df['date'].max()}")
    
    return df


def generate_ml_predictions(panel: pd.DataFrame) -> pd.DataFrame:
    """生成ML模型的预测（简化版）"""
    logger.info("生成ML模型预测（简化版）...")
    
    key_factors = ['eps_ttm', 'roe_ttm', 'operating_revenue_growth_rate', 
                   'Rank1M', 'MAC60']
    
    available_factors = [f for f in key_factors if f in panel.columns]
    
    if not available_factors:
        logger.error("缺少关键因子，无法生成ML预测")
        return pd.DataFrame()
    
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


def simulate_strategy_a_smallcap5(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """策略A: Top10% → EPS>0.5 → 最小市值前5"""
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
        
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        stage1 = df_date.nlargest(n_stage1, 'ml_prediction')
        stage2 = stage1[stage1['eps_ttm'] > EPS_MIN]
        
        if len(stage2) < SMALLCAP_N:
            stage2 = stage1[stage1['eps_ttm'] > 0.1]
            if len(stage2) < SMALLCAP_N:
                stage2 = stage1
        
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
    """策略B: Top10% → EPS>0.5 → 按预测值Top50"""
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
        
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        stage1 = df_date.nlargest(n_stage1, 'ml_prediction')
        stage2 = stage1[stage1['eps_ttm'] > EPS_MIN]
        
        if len(stage2) < PRED_N:
            stage2 = stage1[stage1['eps_ttm'] > 0.1]
            if len(stage2) < PRED_N:
                stage2 = stage1
        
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


def load_rule_strategies() -> List[Strategy]:
    """从top3_strategies.yaml加载所有Rule策略"""
    config_path = _HERE.parent / "rule_library/configs/top3_strategies.yaml"
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    aliases = load_aliases(_HERE.parent / "rule_library/configs/column_aliases.yaml")
    base = load_base_filters(_HERE.parent / "rule_library/configs/small_cap_base.yaml", aliases)
    
    strategies = []
    for strat_config in config['strategies']:
        name = strat_config['name']
        
        # 构建soft_filters
        soft_filters = []
        for rule_dict in strat_config.get('soft_filters', []):
            # 将value/low/high等参数放入params字典
            op = rule_dict['op']
            column = rule_dict['column']
            params = {}
            for key in ['value', 'low', 'high']:
                if key in rule_dict:
                    params[key] = rule_dict[key]
            soft_filters.append(Rule(op=op, column=column, params=params))
        
        # 构建sort_by
        sort_by = None
        if 'sort_by' in strat_config:
            sort_dict = strat_config['sort_by']
            sort_by = Rule(
                op="sort", 
                column=sort_dict['column'], 
                params={"ascending": sort_dict.get('ascending', False)}
            )
        
        strategy = Strategy(
            name=name,
            hard_filters=base,
            soft_filters=soft_filters,
            sort_by=sort_by,
            n_stocks=strat_config.get('n_stocks', 30),
            rebalance_weeks=strat_config.get('rebalance_weeks', 1),
        )
        
        strategies.append(strategy)
    
    return strategies


def simulate_rule_strategy(panel: pd.DataFrame, strategy: Strategy) -> pd.Series:
    """Rule策略回测"""
    logger.info(f"回测Rule策略: {strategy.name}...")
    
    returns = []
    holdings = []
    for date in sorted(panel['date'].unique()):
        df_date = panel[panel['date'] == date]
        
        try:
            selected = apply_strategy(df_date, strategy)
            if len(selected) == 0:
                returns.append(0.0)
                holdings.append(0)
            else:
                ret = selected['pchg'].mean()
                returns.append(ret)
                holdings.append(len(selected))
        except Exception as e:
            logger.debug(f"  {date}: 策略执行失败 - {e}")
            returns.append(0.0)
            holdings.append(0)
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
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
    
    # ML策略1: Top50
    logger.info("\n策略1: ML+10%市值过滤+50")
    strategy_b_returns = simulate_strategy_b_pred50(df_period, ml_pred)
    strategy_b_metrics = calculate_metrics(strategy_b_returns, bench_returns, "ML+10%市值过滤+50")
    strategy_b_metrics['period'] = period_name
    results.append(strategy_b_metrics)
    
    # ML策略2: 小市值前5
    logger.info("\n策略2: ML+10%市值过滤+小市值前5")
    strategy_a_returns = simulate_strategy_a_smallcap5(df_period, ml_pred)
    strategy_a_metrics = calculate_metrics(strategy_a_returns, bench_returns, "ML+10%市值过滤+小市值前5")
    strategy_a_metrics['period'] = period_name
    results.append(strategy_a_metrics)
    
    # Rule策略
    rule_strategies = load_rule_strategies()
    for strategy in rule_strategies:
        logger.info(f"\n策略: {strategy.name}")
        rule_returns = simulate_rule_strategy(df_period, strategy)
        rule_metrics = calculate_metrics(rule_returns, bench_returns, strategy.name)
        rule_metrics['period'] = period_name
        results.append(rule_metrics)
    
    return results


def generate_comparison_report(all_results: List[Dict], output_path: Path):
    """生成对比报告"""
    df = pd.DataFrame(all_results)
    
    logger.info("\n" + "=" * 120)
    logger.info("所有策略历史回测报告（完整15年）")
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
    
    # 保存详细报告
    report_path = output_path.parent / (output_path.stem + '_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 120 + "\n")
        f.write("所有策略历史回测报告（完整15年）\n")
        f.write("=" * 120 + "\n\n")
        
        for period in periods:
            f.write(f"\n时期: {period}\n")
            f.write("-" * 100 + "\n")
            df_period = df[df['period'] == period]
            f.write(df_period.to_string(index=False))
            f.write("\n\n")
    
    logger.info(f"详细报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="历史训练数据CSV文件")
    parser.add_argument("--out", default="data_cache/temp/research/all_strategies_15years.csv")
    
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
