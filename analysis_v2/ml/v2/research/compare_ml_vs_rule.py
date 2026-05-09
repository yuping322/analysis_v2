"""
对比ML模型和Rule Library策略

对比四种策略:
1. ML模型 (Phase 2): 简单Top-50
2. ML模型 + 市值EPS过滤: 先按市值升序+EPS>0过滤，再从中选Top-50
3. Rule Library最优策略 (S0259): 毛利率>30% + PEG<1.0 + 站上MA60
4. ML + Rule组合: 取交集或加权融合

使用方法:
    python3 v2/research/compare_ml_vs_rule.py \
        --data data_cache/ml_data/factors_weekly \
        --date-start 2024-01-01 \
        --date-end 2024-12-31 \
        --out data_cache/temp/research/ml_vs_rule_2024.csv
"""
from __future__ import annotations


import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from v2.rule_library import (
    Strategy,
    load_aliases,
    load_base_filters,
    run_backtest,
)
from v2.rule_library.schema import Rule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("compare")


def load_panel(data_path: str, date_start: str = None, date_end: str = None):
    """加载周频数据面板"""
    import glob
    
    p = Path(data_path)
    if not p.is_dir():
        raise ValueError(f"数据路径不存在: {data_path}")
    
    files = sorted(glob.glob(str(p / "factors_*_all.csv")))
    if not files:
        raise FileNotFoundError(f"未找到数据文件: {data_path}/factors_*.csv")
    
    dfs = []
    for fp in files:
        stem = Path(fp).stem
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        date_str = parts[1]
        try:
            date = pd.to_datetime(date_str, format="%Y%m%d")
        except Exception:
            continue
        if date_start and date < pd.to_datetime(date_start):
            continue
        if date_end and date > pd.to_datetime(date_end):
            continue
        df = pd.read_csv(fp)
        if "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "stock_id"})
        df["date"] = date
        dfs.append(df)
    
    if not dfs:
        raise ValueError("没有符合条件的数据文件")
    
    panel = pd.concat(dfs, ignore_index=True)
    
    # 过滤异常周
    bad = []
    for d, g in panel.groupby("date"):
        valid = g["pchg"].dropna()
        if len(valid) == 0 or (valid == -1.0).sum() > len(valid) * 0.5:
            bad.append(d)
        elif np.isinf(valid).any():
            bad.append(d)
    if bad:
        logger.warning("过滤 %d 个异常周", len(bad))
        panel = panel[~panel["date"].isin(bad)]
    
    logger.info("加载数据: %d 行, %d 周, %d 只股票",
                len(panel), panel["date"].nunique(), panel["stock_id"].nunique())
    return panel


def generate_ml_predictions(panel: pd.DataFrame) -> pd.DataFrame:
    """
    生成ML模型的预测（简化版）
    
    实际应该从 output/phase2/ 加载预测结果
    这里用简单的多因子加权作为替代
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
    logger.info("  生成 %d 个预测", len(result))
    return result


def simulate_ml_simple(panel: pd.DataFrame, ml_pred: pd.DataFrame, n_stocks: int = 50) -> pd.Series:
    """ML模型简单Top-N选股"""
    logger.info(f"模拟ML模型简单Top-{n_stocks}选股...")
    
    merged = panel[['date', 'stock_id', 'pchg']].merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    returns = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        top_n = df_date.nlargest(n_stocks, 'ml_prediction')
        ret = top_n['pchg'].mean()
        returns.append(ret)
    
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_ml_with_filter(panel: pd.DataFrame, ml_pred: pd.DataFrame, n_stocks: int = 50) -> pd.Series:
    """ML模型 + 市值EPS过滤"""
    logger.info(f"模拟ML模型 + 市值EPS过滤 Top-{n_stocks}...")
    
    # 需要市值和EPS字段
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
        
        # 1. 按市值升序排序
        df_sorted = df_date.sort_values('circulating_market_cap', ascending=True)
        
        # 2. 过滤EPS > 0
        df_filtered = df_sorted[df_sorted['eps_ttm'] > 0]
        
        # 3. 从过滤后的股票中选Top-N
        if len(df_filtered) < n_stocks:
            logger.debug(f"  {date}: 过滤后仅{len(df_filtered)}只")
            if len(df_filtered) == 0:
                returns.append(0.0)
                holdings.append(0)
                continue
            ret = df_filtered['pchg'].mean()
            returns.append(ret)
            holdings.append(len(df_filtered))
        else:
            top_n = df_filtered.nlargest(n_stocks, 'ml_prediction')
            ret = top_n['pchg'].mean()
            returns.append(ret)
            holdings.append(len(top_n))
    
    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged['date'].unique()))


def simulate_rule_strategy(panel: pd.DataFrame, strategy: Strategy) -> pd.Series:
    """Rule Library策略回测"""
    logger.info(f"回测Rule策略: {strategy.name}...")
    
    result = run_backtest(panel, strategy, periods_per_year=52)
    
    logger.info(f"  年化收益: {result.metrics['ann_return']*100:.2f}%")
    logger.info(f"  Sortino: {result.metrics['sortino']:.2f}")
    logger.info(f"  平均持仓: {result.avg_holdings:.1f}只")
    
    return result.weekly_returns


def simulate_ml_rule_intersection(panel: pd.DataFrame, ml_pred: pd.DataFrame, 
                                   strategy: Strategy, n_stocks: int = 50) -> pd.Series:
    """ML + Rule 交集策略"""
    logger.info("模拟ML + Rule交集策略...")
    
    from v2.rule_library.engine import apply_strategy
    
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
        rule_selected = apply_strategy(df_date, strategy)
        rule_stocks = set(rule_selected['stock_id']) if len(rule_selected) > 0 else set()
        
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


def generate_comparison_report(results: List[Dict], output_path: Path):
    """生成对比报告"""
    logger.info("\n" + "=" * 100)
    logger.info("ML模型 vs Rule Library 对比报告")
    logger.info("=" * 100)
    
    df = pd.DataFrame(results)
    
    # 打印表格
    print("\n策略表现对比:")
    print("-" * 100)
    print(f"{'策略':<30} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | {'超额收益':<10} | {'胜率':<8}")
    print("-" * 100)
    
    for _, row in df.iterrows():
        print(f"{row['name']:<30} | {row['ann_return']*100:>9.2f}% | {row['sortino']:>8.2f} | "
              f"{row['max_drawdown']*100:>9.2f}% | {row['excess_ann']*100:>9.2f}% | {row['win_rate']*100:>7.2f}%")
    
    print("-" * 100)
    
    # 找出最优策略
    best_sharpe = df.loc[df['sharpe'].idxmax()]
    best_return = df.loc[df['ann_return'].idxmax()]
    
    print(f"\n最优策略（Sharpe）: {best_sharpe['name']} (Sharpe={best_sharpe['sharpe']:.2f})")
    print(f"最高收益策略: {best_return['name']} (年化={best_return['ann_return']*100:.2f}%)")
    
    # 保存CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n结果已保存: {output_path}")
    
    # 保存详细报告
    report_path = output_path.parent / (output_path.stem + '_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("ML模型 vs Rule Library 对比报告\n")
        f.write("=" * 100 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\n")
        f.write(f"最优策略（Sharpe）: {best_sharpe['name']} (Sharpe={best_sharpe['sharpe']:.2f})\n")
        f.write(f"最高收益策略: {best_return['name']} (年化={best_return['ann_return']*100:.2f}%)\n")
    
    logger.info(f"详细报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="周频数据目录")
    parser.add_argument("--date-start", default="2024-01-01")
    parser.add_argument("--date-end", default="2024-12-31")
    parser.add_argument("--n-stocks", type=int, default=50, help="持仓数量")
    parser.add_argument("--out", default="data_cache/temp/research/ml_vs_rule.csv")
    
    args = parser.parse_args()
    
    # 加载数据
    panel = load_panel(args.data, args.date_start, args.date_end)
    
    # 生成ML预测
    ml_pred = generate_ml_predictions(panel)
    
    # 计算基准收益
    bench_returns = panel.groupby('date')['pchg'].mean()
    
    # 策略1: ML简单Top-50
    logger.info("\n" + "=" * 80)
    logger.info("策略1: ML模型简单Top-50")
    logger.info("=" * 80)
    ml_simple_returns = simulate_ml_simple(panel, ml_pred, args.n_stocks)
    ml_simple_metrics = calculate_metrics(ml_simple_returns, bench_returns, "ML简单Top-50")
    
    # 策略2: ML + 市值EPS过滤
    logger.info("\n" + "=" * 80)
    logger.info("策略2: ML模型 + 市值EPS过滤")
    logger.info("=" * 80)
    ml_filter_returns = simulate_ml_with_filter(panel, ml_pred, args.n_stocks)
    ml_filter_metrics = calculate_metrics(ml_filter_returns, bench_returns, "ML+市值EPS过滤")
    
    # 策略3: Rule Library最优策略 (S0259)
    logger.info("\n" + "=" * 80)
    logger.info("策略3: Rule Library最优策略 (S0259)")
    logger.info("=" * 80)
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
    
    rule_returns = simulate_rule_strategy(panel, s0259)
    rule_metrics = calculate_metrics(rule_returns, bench_returns, "Rule_S0259")
    
    # 策略4: ML + Rule交集
    logger.info("\n" + "=" * 80)
    logger.info("策略4: ML + Rule交集")
    logger.info("=" * 80)
    intersection_returns = simulate_ml_rule_intersection(panel, ml_pred, s0259, args.n_stocks)
    intersection_metrics = calculate_metrics(intersection_returns, bench_returns, "ML+Rule交集")
    
    # 基准
    bench_metrics = calculate_metrics(bench_returns, bench_returns, "基准（小票池平均）")
    
    # 生成报告
    results = [
        bench_metrics,
        ml_simple_metrics,
        ml_filter_metrics,
        rule_metrics,
        intersection_metrics,
    ]
    
    generate_comparison_report(results, Path(args.out))


if __name__ == "__main__":
    main()
