"""
研究挖掘完整示例 — 展示如何使用研究挖掘模块的各项功能。

包含：
1. 冠军因子管理
2. 简单的因子评估
3. 因子去重示例
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import json
from datetime import datetime


def demo_champion_registry():
    """演示冠军因子注册表的使用。"""
    print("\n" + "=" * 80)
    print("1. 冠军因子注册表 (ChampionRegistry)")
    print("=" * 80)
    
    from analysis_v2.mining import ChampionRegistry, ChampionFactor
    
    registry = ChampionRegistry()
    
    # 列出所有冠军因子
    champions = registry.list_all()
    print(f"\n当前共有 {len(champions)} 个冠军因子:")
    for i, champ in enumerate(champions[:10], 1):
        print(f"  {i}. {champ.name} - {champ.expression[:50]}...")
        if hasattr(champ, "metrics") and isinstance(champ.metrics, dict):
            score = champ.metrics.get("fitness") or champ.metrics.get("IC_IR")
            if score:
                print(f"     评分: {score:.4f}")
    
    # 获取排行榜
    leaderboard = registry.get_leaderboard()
    print(f"\n排行榜前3名:")
    for i, champ in enumerate(leaderboard[:3], 1):
        score = champ.metrics.get("fitness") if hasattr(champ, "metrics") else "N/A"
        print(f"  {i}. {champ.name} (score: {score})")
    
    return registry


def demo_factor_evaluation():
    """演示简单的因子评估流程。"""
    print("\n" + "=" * 80)
    print("2. 简单因子评估示例")
    print("=" * 80)
    
    from analysis_v2 import FactorAPI
    
    try:
        api = FactorAPI()
        all_factors = api.get_all_factors()
        
        print(f"\nFactorAPI 初始化成功，共有 {len(all_factors)} 个可用因子")
        
        # 展示不同类别的因子数量
        categories = all_factors.groupby("category").size()
        print("\n因子类别分布:")
        for cat, count in categories.items():
            print(f"  {cat}: {count} 个")
        
        # 展示前5个技术因子
        print("\n前5个技术因子:")
        tech_factors = all_factors[all_factors["category"] == "technical"].head()
        for _, row in tech_factors.iterrows():
            print(f"  - {row['factor']}: {row['factor_intro']}")
        
        return True
    except Exception as e:
        print(f"FactorAPI 示例跳过: {e}")
        return False


def demo_simple_mining_workflow():
    """演示一个简单的挖掘工作流程。"""
    print("\n" + "=" * 80)
    print("3. 简单挖掘工作流程示例")
    print("=" * 80)
    
    # 模拟一些数据
    print("\n模拟因子挖掘过程...")
    
    # 模拟生成的因子表达式
    expressions = [
        "SMA(CLOSE, 10) / SMA(CLOSE, 30)",
        "RSI(CLOSE, 14)",
        "(HIGH + LOW) / 2 - CLOSE",
        "VOLUME / SMA(VOLUME, 20)",
    ]
    
    # 模拟评估结果
    results = []
    for i, expr in enumerate(expressions):
        fitness = 0.5 + np.random.random() * 0.3  # 0.5-0.8
        ic_mean = 0.02 + np.random.random() * 0.05
        ic_ir = 0.3 + np.random.random() * 0.5
        results.append({
            "rank": i + 1,
            "expression": expr,
            "fitness": fitness,
            "IC_mean": ic_mean,
            "IC_IR": ic_ir,
        })
    
    # 排序结果
    results = sorted(results, key=lambda x: x["fitness"], reverse=True)
    
    print("\n挖掘结果（按 fitness 排序）:")
    for r in results:
        print(f"  {r['rank']}. {r['expression'][:40]}...")
        print(f"     fitness={r['fitness']:.4f}, IC_IR={r['IC_IR']:.4f}")
    
    return results


def demo_dedup_workflow():
    """演示因子去重工作流程。"""
    print("\n" + "=" * 80)
    print("4. 因子去重示例")
    print("=" * 80)
    
    # 模拟一些因子和它们的相关性
    print("\n模拟因子相关性计算...")
    
    # 模拟因子列表
    factors = [
        "factor_a",
        "factor_b", 
        "factor_c",
        "factor_d",
        "factor_e",
    ]
    
    # 模拟相关性矩阵
    corr_matrix = pd.DataFrame([
        [1.0, 0.85, 0.15, 0.25, 0.05],
        [0.85, 1.0, 0.20, 0.30, 0.10],
        [0.15, 0.20, 1.0, 0.75, 0.35],
        [0.25, 0.30, 0.75, 1.0, 0.45],
        [0.05, 0.10, 0.35, 0.45, 1.0],
    ], index=factors, columns=factors)
    
    print("\n相关性矩阵:")
    print(corr_matrix.round(2))
    
    # 简单去重逻辑
    threshold = 0.7
    kept = []
    removed = []
    
    for factor in factors:
        # 检查是否与已保留的因子高度相关
        redundant = False
        for kept_factor in kept:
            if corr_matrix.loc[factor, kept_factor] > threshold:
                redundant = True
                removed.append({
                    "factor": factor,
                    "correlated_with": kept_factor,
                    "correlation": corr_matrix.loc[factor, kept_factor]
                })
                break
        
        if not redundant:
            kept.append(factor)
    
    print(f"\n去重结果（阈值 {threshold}）:")
    print(f"  保留因子: {len(kept)} 个 - {kept}")
    print(f"  移除因子: {len(removed)} 个")
    for r in removed:
        print(f"    - {r['factor']} (与 {r['correlated_with']} 相关度 {r['correlation']:.2f})")
    
    return kept, removed


def demo_visualization_prep():
    """演示可视化数据准备。"""
    print("\n" + "=" * 80)
    print("5. 可视化数据准备")
    print("=" * 80)
    
    # 模拟一些回测结果数据用于可视化
    dates = pd.bdate_range("2024-01-01", periods=252)
    np.random.seed(42)
    
    # 模拟策略净值
    strategy_returns = np.random.normal(0.001, 0.02, 252)
    benchmark_returns = np.random.normal(0.0008, 0.018, 252)
    
    strategy_nav = (1 + pd.Series(strategy_returns, index=dates)).cumprod()
    benchmark_nav = (1 + pd.Series(benchmark_returns, index=dates)).cumprod()
    
    # 计算回撤
    def calculate_drawdown(nav):
        running_max = nav.cummax()
        drawdown = (nav - running_max) / running_max
        return drawdown
    
    strategy_drawdown = calculate_drawdown(strategy_nav)
    
    # 计算一些指标
    total_return = (strategy_nav.iloc[-1] / strategy_nav.iloc[0]) - 1
    sharpe = np.mean(strategy_returns) / np.std(strategy_returns) * np.sqrt(252)
    max_dd = strategy_drawdown.min()
    
    print("\n模拟策略回测结果:")
    print(f"  总收益率: {total_return:.2%}")
    print(f"  夏普比率: {sharpe:.2f}")
    print(f"  最大回撤: {max_dd:.2%}")
    
    # 保存示例结果
    output_dir = Path(__file__).parent / "demo_output"
    output_dir.mkdir(exist_ok=True)
    
    results = {
        "strategy": {
            "total_return": float(total_return),
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(max_dd),
        },
        "nav": {
            "strategy": strategy_nav.tolist(),
            "benchmark": benchmark_nav.tolist(),
            "dates": [d.strftime("%Y-%m-%d") for d in dates]
        }
    }
    
    output_file = output_dir / "mining_results_example.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存至: {output_file}")
    
    return output_file


def main():
    print("\n" + "=" * 80)
    print("研究挖掘完整示例 (Mining Demo)")
    print("=" * 80)
    
    # 运行所有演示
    registry = demo_champion_registry()
    demo_factor_evaluation()
    mining_results = demo_simple_mining_workflow()
    kept_factors, removed_factors = demo_dedup_workflow()
    output_file = demo_visualization_prep()
    
    print("\n" + "=" * 80)
    print("所有演示完成！")
    print("=" * 80)
    
    print("\n主要功能回顾:")
    print("  1. 冠军因子管理 - 注册、查询、排行榜")
    print("  2. 因子评估 - 通过 FactorAPI 访问因子库")
    print("  3. 因子挖掘 - 表达式生成与评估")
    print("  4. 因子去重 - 基于相关性的去重")
    print("  5. 结果输出 - JSON 格式保存")
    
    print("\n进一步探索:")
    print("  - CLI: analysis-v2 research --help")
    print("  - 脚本: scripts/mining/")
    print("  - 模块: analysis_v2.mining")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
