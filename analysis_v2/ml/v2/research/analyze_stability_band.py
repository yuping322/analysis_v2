"""
分析策略条件的稳定带

测试不同参数阈值对策略表现的影响，找出"稳定带"条件。

使用方法:
    # 分析毛利率阈值
    python3 v2/research/analyze_stability_band.py \
        --data data_cache/ml_data/factors_weekly \
        --param 毛利率 \
        --values 0.15,0.20,0.25,0.30,0.35,0.40,0.45 \
        --out output/research/stability_毛利率.csv
    
    # 分析ROE阈值
    python3 v2/research/analyze_stability_band.py \
        --data data_cache/ml_data/factors_weekly \
        --param ROE \
        --values 0.05,0.08,0.10,0.12,0.15,0.18,0.20 \
        --out output/research/stability_ROE.csv
    
    # 分析EPS阈值
    python3 v2/research/analyze_stability_band.py \
        --data data_cache/ml_data/factors_weekly \
        --param EPS \
        --values 0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0 \
        --out output/research/stability_EPS.csv
"""
from __future__ import annotations


import argparse
import logging
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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
logger = logging.getLogger("stability")


def load_panel(data_path: str, date_start: str = None, date_end: str = None):
    """加载周频数据面板"""
    import glob
    
    p = Path(data_path)
    files = sorted(glob.glob(str(p / "factors_*_all.csv")))
    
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
        panel = panel[~panel["date"].isin(bad)]
    
    return panel


def analyze_parameter_sensitivity(
    panel: pd.DataFrame,
    param_name: str,
    param_values: List[float],
    base_filters: List[Rule],
    aliases: dict,
    fixed_conditions: List[dict] = None,
) -> pd.DataFrame:
    """分析参数敏感性"""
    
    # 解析列名
    real_column = aliases.get(param_name, param_name)
    
    logger.info(f"\n{'='*80}")
    logger.info(f"参数敏感性分析: {param_name} ({real_column})")
    logger.info(f"测试值: {param_values}")
    logger.info(f"{'='*80}")
    
    results = []
    for value in param_values:
        logger.info(f"\n测试 {param_name} > {value:.3f}")
        
        # 构建策略
        soft_filters = [Rule(op="gt", column=real_column, params={"value": value})]
        
        # 添加固定条件
        if fixed_conditions:
            for cond in fixed_conditions:
                col = aliases.get(cond['column'], cond['column'])
                params = {k: v for k, v in cond.items() if k not in ['op', 'column']}
                soft_filters.append(Rule(op=cond['op'], column=col, params=params))
        
        # 添加排序
        sort_rule = Rule(op="sort", column=aliases.get("近一月动量", "Rank1M"), 
                        params={"ascending": False})
        
        strategy = Strategy(
            name=f"{param_name}_{value:.3f}",
            hard_filters=base_filters,
            soft_filters=soft_filters,
            sort_by=sort_rule,
            n_stocks=30,
            rebalance_weeks=1,
        )
        
        # 回测
        result = run_backtest(panel, strategy, periods_per_year=52)
        
        # 记录结果
        row = {
            'param_name': param_name,
            'param_value': value,
            'ann_return': result.metrics['ann_return'],
            'ann_vol': result.metrics['ann_vol'],
            'sharpe': result.metrics['sharpe'],
            'sortino': result.metrics['sortino'],
            'max_drawdown': result.metrics['max_drawdown'],
            'calmar': result.metrics['calmar'],
            'ir': result.metrics['ir'],
            'win_rate': result.metrics['win_rate'],
            'avg_holdings': result.avg_holdings,
            'fill_rate': result.fill_rate,
            'composite_score': result.composite_score,
        }
        
        logger.info(f"  年化收益: {row['ann_return']*100:.2f}%")
        logger.info(f"  Sortino: {row['sortino']:.2f}") 
        logger.info(f"  平均持仓: {row['avg_holdings']:.1f}只")
        logger.info(f"  综合得分: {row['composite_score']:.2f}")
        
        results.append(row)
    
    return pd.DataFrame(results)


def identify_stability_band(df: pd.DataFrame, threshold: float = 0.0) -> dict:
    """识别稳定带"""
    
    # 找出得分>threshold的参数范围
    good_results = df[df['composite_score'] > threshold]
    
    if len(good_results) == 0:
        return {
            'has_stability_band': False,
            'min_value': None,
            'max_value': None,
            'optimal_value': None,
            'avg_return': 0,
            'avg_sortino': 0,
        }
    
    # 最优值
    best_idx = good_results['composite_score'].idxmax()
    optimal_value = good_results.loc[best_idx, 'param_value']
    
    return {
        'has_stability_band': True,
        'min_value': good_results['param_value'].min(),
        'max_value': good_results['param_value'].max(),
        'optimal_value': optimal_value,
        'avg_return': good_results['ann_return'].mean(),
        'avg_sortino': good_results['sortino'].mean(),
        'avg_holdings': good_results['avg_holdings'].mean(),
        'n_good_values': len(good_results),
    }


def plot_sensitivity(df: pd.DataFrame, param_name: str, output_path: Path):
    """绘制敏感性分析图"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'{param_name} 参数敏感性分析', fontsize=16, fontproperties='SimHei')
    
    # 年化收益
    ax1 = axes[0, 0]
    ax1.plot(df['param_value'], df['ann_return'] * 100, 'o-', linewidth=2)
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.3)
    ax1.set_xlabel(f'{param_name} 阈值', fontproperties='SimHei')
    ax1.set_ylabel('年化收益 (%)', fontproperties='SimHei')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('年化收益 vs 阈值', fontproperties='SimHei')
    
    # Sortino比率
    ax2 = axes[0, 1]
    ax2.plot(df['param_value'], df['sortino'], 'o-', linewidth=2, color='green')
    ax2.axhline(y=0, color='r', linestyle='--', alpha=0.3)
    ax2.set_xlabel(f'{param_name} 阈值', fontproperties='SimHei')
    ax2.set_ylabel('Sortino比率', fontproperties='SimHei')
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Sortino比率 vs 阈值', fontproperties='SimHei')
    
    # 平均持仓
    ax3 = axes[1, 0]
    ax3.plot(df['param_value'], df['avg_holdings'], 'o-', linewidth=2, color='orange')
    ax3.set_xlabel(f'{param_name} 阈值', fontproperties='SimHei')
    ax3.set_ylabel('平均持仓数', fontproperties='SimHei')
    ax3.grid(True, alpha=0.3)
    ax3.set_title('平均持仓 vs 阈值', fontproperties='SimHei')
    
    # 综合得分
    ax4 = axes[1, 1]
    ax4.plot(df['param_value'], df['composite_score'], 'o-', linewidth=2, color='purple')
    ax4.axhline(y=0, color='r', linestyle='--', alpha=0.3)
    ax4.set_xlabel(f'{param_name} 阈值', fontproperties='SimHei')
    ax4.set_ylabel('综合得分', fontproperties='SimHei')
    ax4.grid(True, alpha=0.3)
    ax4.set_title('综合得分 vs 阈值', fontproperties='SimHei')
    
    plt.tight_layout()
    
    # 保存图片
    plot_path = output_path.parent / (output_path.stem + '.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    logger.info(f"图表已保存: {plot_path}")
    plt.close()


def generate_stability_report(df: pd.DataFrame, stability_band: dict, 
                              param_name: str, output_path: Path):
    """生成稳定带分析报告"""
    
    logger.info("\n" + "=" * 80)
    logger.info(f"{param_name} 稳定带分析报告")
    logger.info("=" * 80)
    
    # 打印结果表格
    print(f"\n{'阈值':<10} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
          f"{'平均持仓':<10} | {'综合得分':<10}")
    print("-" * 80)
    
    for _, row in df.iterrows():
        print(f"{row['param_value']:<10.3f} | {row['ann_return']*100:>9.2f}% | "
              f"{row['sortino']:>8.2f} | {row['max_drawdown']*100:>9.2f}% | "
              f"{row['avg_holdings']:>9.1f}只 | {row['composite_score']:>10.2f}")
    
    print("-" * 80)
    
    # 稳定带分析
    if stability_band['has_stability_band']:
        print(f"\n✅ 发现稳定带:")
        print(f"  参数范围: {stability_band['min_value']:.3f} - {stability_band['max_value']:.3f}")
        print(f"  最优值: {stability_band['optimal_value']:.3f}")
        print(f"  稳定带内平均年化收益: {stability_band['avg_return']*100:.2f}%")
        print(f"  稳定带内平均Sortino: {stability_band['avg_sortino']:.2f}")
        print(f"  稳定带内平均持仓: {stability_band['avg_holdings']:.1f}只")
        print(f"  有效参数值数量: {stability_band['n_good_values']}/{len(df)}")
    else:
        print(f"\n❌ 未发现稳定带（所有参数值得分均<0）")
    
    # 保存CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n结果已保存: {output_path}")
    
    # 保存详细报告
    report_path = output_path.parent / (output_path.stem + '_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{param_name} 稳定带分析报告\n")
        f.write("=" * 80 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\n")
        
        if stability_band['has_stability_band']:
            f.write("稳定带分析:\n")
            f.write(f"  参数范围: {stability_band['min_value']:.3f} - {stability_band['max_value']:.3f}\n")
            f.write(f"  最优值: {stability_band['optimal_value']:.3f}\n")
            f.write(f"  平均年化收益: {stability_band['avg_return']*100:.2f}%\n")
            f.write(f"  平均Sortino: {stability_band['avg_sortino']:.2f}\n")
            f.write(f"  有效参数值: {stability_band['n_good_values']}/{len(df)}\n")
        else:
            f.write("未发现稳定带\n")
    
    logger.info(f"详细报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="周频数据目录")
    parser.add_argument("--param", required=True, help="参数名（如'毛利率'、'ROE'、'EPS'）")
    parser.add_argument("--values", required=True, help="参数值列表，逗号分隔")
    parser.add_argument("--fixed", default=None, help="固定条件JSON（可选）")
    parser.add_argument("--date-start", default="2024-01-01")
    parser.add_argument("--date-end", default="2024-12-31")
    parser.add_argument("--out", required=True, help="输出CSV路径")
    
    args = parser.parse_args()
    
    # 加载配置
    aliases = load_aliases(_HERE.parent / "rule_library/configs/column_aliases.yaml")
    base = load_base_filters(_HERE.parent / "rule_library/configs/small_cap_base.yaml", aliases)
    
    # 解析参数值
    param_values = [float(v.strip()) for v in args.values.split(",")]
    
    # 解析固定条件
    fixed_conditions = None
    if args.fixed:
        import json
        fixed_conditions = json.loads(args.fixed)
    
    # 加载数据
    panel = load_panel(args.data, args.date_start, args.date_end)
    
    # 分析敏感性
    df = analyze_parameter_sensitivity(
        panel, args.param, param_values, base, aliases, fixed_conditions
    )
    
    # 识别稳定带
    stability_band = identify_stability_band(df, threshold=0.0)
    
    # 生成报告
    generate_stability_report(df, stability_band, args.param, Path(args.out))
    
    # 绘制图表
    try:
        plot_sensitivity(df, args.param, Path(args.out))
    except Exception as e:
        logger.warning(f"绘图失败: {e}")


if __name__ == "__main__":
    main()
