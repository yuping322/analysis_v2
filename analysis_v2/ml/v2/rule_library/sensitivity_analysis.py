"""
参数敏感性分析工具

用于分析单个参数变化对策略表现的影响，找出"稳定带"条件。

使用示例:
    python3 v2/rule_library/sensitivity_analysis.py \
        --data data_cache/ml_data/factors_weekly \
        --param 毛利率 \
        --values 0.15,0.20,0.25,0.30,0.35,0.40 \
        --out data_cache/temp/rule_search/sensitivity_毛利率.csv

    python3 v2/rule_library/sensitivity_analysis.py \
        --data data_cache/ml_data/factors_weekly \
        --param ROE \
        --values 0.05,0.08,0.10,0.12,0.15,0.18 \
        --out data_cache/temp/rule_search/sensitivity_ROE.csv
"""
from __future__ import annotations


import argparse
import logging
import sys
from pathlib import Path
from typing import List

import pandas as pd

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
logger = logging.getLogger("sensitivity")


def load_panel(data_path: str, date_start: str = None, date_end: str = None):
    """加载周频数据面板"""
    import glob
    import numpy as np
    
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


def run_sensitivity_analysis(
    panel: pd.DataFrame,
    param_name: str,
    param_values: List[float],
    base_filters: List[Rule],
    aliases: dict,
    fixed_conditions: List[dict] = None,
    sort_by: dict = None,
    n_stocks: int = 30,
) -> pd.DataFrame:
    """
    运行参数敏感性分析
    
    Parameters
    ----------
    panel : DataFrame
        数据面板
    param_name : str
        要分析的参数名（如"毛利率"、"ROE"）
    param_values : List[float]
        参数值列表（如[0.20, 0.25, 0.30, 0.35]）
    base_filters : List[Rule]
        基础排雷规则
    aliases : dict
        列名映射
    fixed_conditions : List[dict]
        固定的其他条件（如[{op: 'gt', column: 'MAC60', value: 1.0}]）
    sort_by : dict
        排序方式（如{column: 'Rank1M', ascending: False}）
    n_stocks : int
        持仓数量
    
    Returns
    -------
    DataFrame
        敏感性分析结果
    """
    # 解析列名
    real_column = aliases.get(param_name, param_name)
    
    results = []
    for value in param_values:
        logger.info("测试 %s > %.3f", param_name, value)
        
        # 构建策略
        soft_filters = [Rule(op="gt", column=real_column, value=value)]
        if fixed_conditions:
            for cond in fixed_conditions:
                soft_filters.append(Rule(**cond))
        
        sort_rule = None
        if sort_by:
            sort_rule = Rule(
                op="sort",
                column=aliases.get(sort_by["column"], sort_by["column"]),
                params={"ascending": sort_by.get("ascending", False)}
            )
        
        strategy = Strategy(
            name=f"{param_name}_{value:.3f}",
            hard_filters=base_filters,
            soft_filters=soft_filters,
            sort_by=sort_rule,
            n_stocks=n_stocks,
            rebalance_weeks=1,
        )
        
        # 回测
        result = run_backtest(panel, strategy)
        
        # 记录结果
        row = {
            "param_name": param_name,
            "param_value": value,
            "ann_return": result.metrics["ann_return"],
            "ann_vol": result.metrics["ann_vol"],
            "sharpe": result.metrics["sharpe"],
            "sortino": result.metrics["sortino"],
            "max_drawdown": result.metrics["max_drawdown"],
            "calmar": result.metrics["calmar"],
            "ir": result.metrics["ir"],
            "win_rate": result.metrics["win_rate"],
            "avg_holdings": result.avg_holdings,
            "fill_rate": result.fill_rate,
            "composite_score": result.composite_score,
            "hard_rollback": result.hard_rollback,
        }
        results.append(row)
        
        logger.info("  → 年化: %.2f%%, Sortino: %.2f, 持仓: %.1f只",
                    row["ann_return"] * 100, row["sortino"], row["avg_holdings"])
    
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="周频数据目录")
    parser.add_argument("--param", required=True, help="参数名（如'毛利率'、'ROE'）")
    parser.add_argument("--values", required=True, help="参数值列表，逗号分隔（如'0.20,0.25,0.30'）")
    parser.add_argument("--fixed", default=None,
                        help="固定条件，JSON格式（如'[{\"op\":\"gt\",\"column\":\"MAC60\",\"value\":1.0}]'）")
    parser.add_argument("--sort", default="Rank1M", help="排序列名（默认'Rank1M'）")
    parser.add_argument("--n-stocks", type=int, default=30, help="持仓数量")
    parser.add_argument("--aliases",
                        default=str(_HERE / "configs/column_aliases.yaml"))
    parser.add_argument("--base",
                        default=str(_HERE / "configs/small_cap_base.yaml"))
    parser.add_argument("--date-start", default=None)
    parser.add_argument("--date-end", default=None)
    parser.add_argument("--out", required=True, help="输出CSV路径")
    
    args = parser.parse_args()
    
    # 加载配置
    aliases = load_aliases(args.aliases) if args.aliases else {}
    base = load_base_filters(args.base, aliases) if args.base else []
    
    # 解析参数值
    param_values = [float(v.strip()) for v in args.values.split(",")]
    
    # 解析固定条件
    fixed_conditions = None
    if args.fixed:
        import json
        fixed_conditions = json.loads(args.fixed)
    
    # 加载数据
    panel = load_panel(args.data, args.date_start, args.date_end)
    
    # 运行分析
    logger.info("=" * 70)
    logger.info("参数敏感性分析: %s", args.param)
    logger.info("测试值: %s", param_values)
    logger.info("=" * 70)
    
    results = run_sensitivity_analysis(
        panel=panel,
        param_name=args.param,
        param_values=param_values,
        base_filters=base,
        aliases=aliases,
        fixed_conditions=fixed_conditions,
        sort_by={"column": args.sort, "ascending": False},
        n_stocks=args.n_stocks,
    )
    
    # 保存结果
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("结果已保存: %s", out_path)
    
    # 打印摘要
    logger.info("\n" + "=" * 70)
    logger.info("敏感性分析结果摘要:")
    logger.info("=" * 70)
    print(results[["param_value", "ann_return", "sortino", "max_drawdown", 
                   "avg_holdings", "composite_score"]].to_string(index=False))
    
    # 找出最优值
    best_idx = results["composite_score"].idxmax()
    best_row = results.iloc[best_idx]
    logger.info("\n最优参数值: %.3f", best_row["param_value"])
    logger.info("  年化收益: %.2f%%", best_row["ann_return"] * 100)
    logger.info("  Sortino: %.2f", best_row["sortino"])
    logger.info("  综合得分: %.2f", best_row["composite_score"])
    
    # 分析稳定带
    good_results = results[results["composite_score"] > 0]
    if len(good_results) > 0:
        logger.info("\n稳定带（得分>0）:")
        logger.info("  参数范围: %.3f - %.3f",
                    good_results["param_value"].min(),
                    good_results["param_value"].max())
        logger.info("  平均年化: %.2f%%", good_results["ann_return"].mean() * 100)
        logger.info("  平均Sortino: %.2f", good_results["sortino"].mean())


if __name__ == "__main__":
    main()
