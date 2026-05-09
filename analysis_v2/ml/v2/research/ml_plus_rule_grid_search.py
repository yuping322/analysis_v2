"""
ML Top10% + Rule网格搜索

流程:
1. ML模型选出Top10%作为候选池
2. 在Top10%内应用Rule Library的网格搜索
3. 找出最优的Rule策略组合

使用方法:
    python3 v2/research/ml_plus_rule_grid_search.py \
        --data data_cache/ml_data/factors_weekly \
        --date-start 2024-01-01 \
        --date-end 2024-12-31 \
        --out data_cache/temp/research/ml_rule_grid_2024.csv
"""
from __future__ import annotations


import argparse
import logging
import sys
from pathlib import Path
from typing import List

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
    run_backtest,
)
from v2.rule_library.schema import Rule, SearchSpace
from v2.rule_library.search import expand_search_space

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ml_rule_grid")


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


def filter_ml_top10(panel: pd.DataFrame, ml_pred: pd.DataFrame, top_pct: float = 0.10) -> pd.DataFrame:
    """用ML模型筛选出Top10%作为候选池"""
    logger.info(f"筛选ML Top{top_pct*100:.0f}%作为候选池...")
    
    merged = panel.merge(
        ml_pred[['date', 'stock_id', 'ml_prediction']],
        on=['date', 'stock_id'],
        how='inner'
    )
    
    filtered_dfs = []
    for date in sorted(merged['date'].unique()):
        df_date = merged[merged['date'] == date]
        n_top = max(int(len(df_date) * top_pct), 50)
        top_stocks = df_date.nlargest(n_top, 'ml_prediction')
        filtered_dfs.append(top_stocks)
    
    result = pd.concat(filtered_dfs, ignore_index=True)
    logger.info(f"  筛选后: {len(result)} 行, 平均每周 {len(result)/merged['date'].nunique():.1f} 只")
    
    return result


def load_search_space() -> SearchSpace:
    """加载搜索空间配置"""
    config_path = _HERE.parent / "rule_library/configs/search_space.yaml"
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    search_config = config['search']
    
    # 加载base_filters
    aliases = load_aliases(_HERE.parent / "rule_library/configs/column_aliases.yaml")
    base = load_base_filters(_HERE.parent / "rule_library/configs/small_cap_base.yaml", aliases)
    
    # 构建SearchSpace
    from v2.rule_library.schema import FilterChoice
    
    filter_choices = []
    for choice_config in search_config['filter_choices']:
        name = choice_config['name']
        variants = []
        for variant in choice_config['variants']:
            if variant is None:
                variants.append(None)
            else:
                # 将value/low/high等参数放入params字典
                op = variant['op']
                column = variant['column']
                params = {}
                for key in ['value', 'low', 'high']:
                    if key in variant:
                        params[key] = variant[key]
                variants.append(Rule(op=op, column=column, params=params))
        
        filter_choices.append(FilterChoice(name=name, variants=variants))
    
    # 构建sort_keys
    sort_keys = []
    for sort_config in search_config['sort_keys']:
        sort_keys.append(Rule(
            op="sort",
            column=sort_config['column'],
            params={"ascending": sort_config.get('ascending', False)}
        ))
    
    search_space = SearchSpace(
        base_filters=base,
        filter_choices=filter_choices,
        sort_keys=sort_keys,
        n_stocks_options=search_config['n_stocks_options'],
        stage1_top_pcts=search_config.get('stage1_top_pcts', [None]),
        rebalance_weeks=search_config['rebalance_weeks'],
        max_combinations=search_config['max_combinations'],
        random_seed=search_config['random_seed'],
    )
    
    return search_space


def run_grid_search(ml_filtered_panel: pd.DataFrame, search_space: SearchSpace) -> pd.DataFrame:
    """在ML筛选后的数据上运行Rule网格搜索"""
    
    # 展开搜索空间
    logger.info("展开搜索空间...")
    strategies = expand_search_space(search_space, name_prefix="ML_Rule_")
    logger.info(f"  生成 {len(strategies)} 个策略组合")
    
    # 回测所有策略
    results = []
    for i, strategy in enumerate(strategies):
        if (i + 1) % 50 == 0:
            logger.info(f"  进度: {i+1}/{len(strategies)}")
        
        try:
            result = run_backtest(ml_filtered_panel, strategy, periods_per_year=52)
            
            results.append({
                'name': strategy.name,
                'label': strategy.meta.get('label', ''),
                'n_weeks': len(result.weekly_returns),
                'ann_return': result.metrics['ann_return'],
                'ann_vol': result.metrics['ann_vol'],
                'sharpe': result.metrics['sharpe'],
                'sortino': result.metrics['sortino'],
                'max_drawdown': result.metrics['max_drawdown'],
                'calmar': result.metrics['calmar'],
                'win_rate': result.metrics['win_rate'],
                'avg_holdings': result.avg_holdings,
                'fill_rate': result.fill_rate,
                'n_stocks': strategy.n_stocks,
            })
        except Exception as e:
            logger.debug(f"  策略 {strategy.name} 回测失败: {e}")
            continue
    
    df = pd.DataFrame(results)
    logger.info(f"\n成功回测 {len(df)} 个策略")
    
    return df


def generate_report(results_df: pd.DataFrame, output_path: Path):
    """生成报告"""
    
    # 按Sharpe排序
    df_sorted = results_df.sort_values('sharpe', ascending=False)
    
    logger.info("\n" + "=" * 120)
    logger.info("ML Top10% + Rule网格搜索 - Top 20 策略")
    logger.info("=" * 120)
    
    print(f"\n{'排名':<5} | {'策略名':<20} | {'年化收益':<10} | {'Sortino':<8} | "
          f"{'最大回撤':<10} | {'平均持仓':<10} | {'持仓数':<8}")
    print("-" * 120)
    
    for idx, (_, row) in enumerate(df_sorted.head(20).iterrows(), 1):
        print(f"{idx:<5} | {row['name']:<20} | {row['ann_return']*100:>9.2f}% | "
              f"{row['sortino']:>8.2f} | {row['max_drawdown']*100:>9.2f}% | "
              f"{row['avg_holdings']:>9.1f} | {row['n_stocks']:>8.0f}")
    
    # 保存完整结果
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_sorted.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n完整结果已保存: {output_path}")
    
    # 保存Top策略的详细信息
    top_path = output_path.parent / (output_path.stem + '_top20.txt')
    with open(top_path, 'w', encoding='utf-8') as f:
        f.write("=" * 120 + "\n")
        f.write("ML Top10% + Rule网格搜索 - Top 20 策略详细信息\n")
        f.write("=" * 120 + "\n\n")
        
        for idx, (_, row) in enumerate(df_sorted.head(20).iterrows(), 1):
            f.write(f"\n{'='*100}\n")
            f.write(f"排名 #{idx}: {row['name']}\n")
            f.write(f"{'='*100}\n")
            f.write(f"策略配置: {row['label']}\n\n")
            f.write(f"年化收益:   {row['ann_return']*100:>8.2f}%\n")
            f.write(f"Sortino:    {row['sortino']:>8.2f}\n")
            f.write(f"Sharpe:     {row['sharpe']:>8.2f}\n")
            f.write(f"最大回撤:   {row['max_drawdown']*100:>8.2f}%\n")
            f.write(f"Calmar:     {row['calmar']:>8.2f}\n")
            f.write(f"胜率:       {row['win_rate']*100:>8.2f}%\n")
            f.write(f"平均持仓:   {row['avg_holdings']:>8.1f} 只\n")
            f.write(f"目标持仓:   {row['n_stocks']:>8.0f} 只\n")
            f.write(f"填充率:     {row['fill_rate']*100:>8.2f}%\n")
    
    logger.info(f"Top20详细信息已保存: {top_path}")
    
    # 分析最优策略的特征
    logger.info("\n" + "=" * 120)
    logger.info("最优策略特征分析")
    logger.info("=" * 120)
    
    top10 = df_sorted.head(10)
    
    print(f"\nTop10策略的平均指标:")
    print(f"  年化收益: {top10['ann_return'].mean()*100:.2f}%")
    print(f"  Sortino:  {top10['sortino'].mean():.2f}")
    print(f"  最大回撤: {top10['max_drawdown'].mean()*100:.2f}%")
    print(f"  平均持仓: {top10['avg_holdings'].mean():.1f} 只")
    
    # 分析持仓数量分布
    print(f"\nTop10策略的持仓数量分布:")
    for n in sorted(top10['n_stocks'].unique()):
        count = (top10['n_stocks'] == n).sum()
        print(f"  {n}只: {count} 个策略")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="周频数据目录")
    parser.add_argument("--date-start", default="2024-01-01")
    parser.add_argument("--date-end", default="2024-12-31")
    parser.add_argument("--ml-top-pct", type=float, default=0.10, 
                       help="ML筛选的百分比（默认0.10即Top10%）")
    parser.add_argument("--out", default="data_cache/temp/research/ml_rule_grid.csv")
    
    args = parser.parse_args()
    
    # 1. 加载数据
    panel = load_panel(args.data, args.date_start, args.date_end)
    
    # 2. 生成ML预测
    ml_pred = generate_ml_predictions(panel)
    
    # 3. 用ML筛选Top10%
    ml_filtered_panel = filter_ml_top10(panel, ml_pred, args.ml_top_pct)
    
    # 4. 加载搜索空间
    search_space = load_search_space()
    
    # 5. 在ML筛选后的数据上运行Rule网格搜索
    results_df = run_grid_search(ml_filtered_panel, search_space)
    
    # 6. 生成报告
    generate_report(results_df, Path(args.out))


if __name__ == "__main__":
    main()
