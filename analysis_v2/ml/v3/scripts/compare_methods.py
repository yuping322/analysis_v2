"""
对比脚本：当前方法 vs 滚动回测

用法：
    cd autoresearch_ml_joinquant_factor_v2
    python3 v3/scripts/compare_methods.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import PROJECT_ROOT

_OUTPUT_V3 = PROJECT_ROOT / "output" / "v3"

def load_current_baseline():
    """加载当前基线结果（2026-01-01 ~ 2026-04-13）。"""
    report_path = _OUTPUT_V3 / "report_20260424_223040.json"
    ...
    out_dir = _OUTPUT_V3 / "rolling_backtest"
    
    if not out_dir.exists():
        print(f"⚠️  滚动回测结果目录不存在：{out_dir}")
        print(f"    请先运行：python3 v3/pipelines/rolling_backtest.py")
        return None
    
    # 找最新的摘要文件
    summary_files = sorted(out_dir.glob("rolling_summary_*.json"))
    if not summary_files:
        print(f"⚠️  未找到滚动回测摘要文件")
        return None
    
    latest = summary_files[-1]
    print(f"✓ 加载滚动回测结果：{latest.name}")
    
    with open(latest) as f:
        summary = json.load(f)
    
    metrics = summary.get("overall_metrics", {})
    ic_stats = summary.get("ic_stats", {})
    
    return {
        "method": "滚动回测（严格 OOS）",
        "period": f"{summary['args']['start']} ~ {summary['args']['end']}",
        "annual_return": metrics.get("annual_return", 0) * 100,
        "sharpe_ratio": metrics.get("sharpe_ratio", 0),
        "max_drawdown": metrics.get("max_drawdown", 0) * 100,
        "avg_turnover": metrics.get("avg_turnover", 0) * 100,
        "mean_ic": ic_stats.get("mean", 0),
        "ic_ir": ic_stats.get("ir", 0),
        "ic_positive_rate": ic_stats.get("positive_rate", 0) * 100,
        "n_folds": len(summary.get("folds", [])),
    }


def print_comparison(baseline, rolling):
    """打印对比表格。"""
    print(f"\n{'='*100}")
    print(f"方法对比：当前基线 vs 滚动回测")
    print(f"{'='*100}\n")
    
    if baseline is None and rolling is None:
        print("⚠️  无可用结果，请先运行回测")
        return
    
    # 表头
    print(f"{'指标':<20} {'当前基线':>20} {'滚动回测':>20} {'差异':>20} {'说明':<30}")
    print(f"{'-'*100}")
    
    # 数据行
    rows = [
        ("回测区间", "period", "period", None, ""),
        ("年化收益 (%)", "annual_return", "annual_return", "annual_return", "下降是正常的（去掉未来信息）"),
        ("Sharpe 比率", "sharpe_ratio", "sharpe_ratio", "sharpe_ratio", "更真实的风险调整收益"),
        ("最大回撤 (%)", "max_drawdown", "max_drawdown", "max_drawdown", "更完整的历史回测"),
        ("日均换手 (%)", "avg_turnover", "avg_turnover", "avg_turnover", "降噪层生效"),
        ("均值 IC", "mean_ic", "mean_ic", "mean_ic", "严格 OOS 后 IC 会下降"),
        ("IC IR", "ic_ir", "ic_ir", "ic_ir", "IC 稳定性"),
        ("IC 正比率 (%)", "ic_positive_rate", "ic_positive_rate", "ic_positive_rate", "预测方向准确率"),
    ]
    
    for label, base_key, roll_key, diff_key, note in rows:
        base_val = baseline.get(base_key, "N/A") if baseline else "N/A"
        roll_val = rolling.get(roll_key, "N/A") if rolling else "N/A"
        
        # 格式化
        if isinstance(base_val, (int, float)):
            base_str = f"{base_val:.2f}"
        else:
            base_str = str(base_val)
        
        if isinstance(roll_val, (int, float)):
            roll_str = f"{roll_val:.2f}"
        else:
            roll_str = str(roll_val)
        
        # 计算差异
        if diff_key and isinstance(base_val, (int, float)) and isinstance(roll_val, (int, float)):
            diff = roll_val - base_val
            diff_str = f"{diff:+.2f}"
        else:
            diff_str = "-"
        
        print(f"{label:<20} {base_str:>20} {roll_str:>20} {diff_str:>20} {note:<30}")
    
    print(f"{'-'*100}\n")
    
    # 可信度评估
    print(f"可信度评估：")
    if baseline:
        print(f"  当前基线：⚠️  低（存在未来信息泄露）")
    if rolling:
        print(f"  滚动回测：✅ 高（严格 OOS + T+1 语义）")
        print(f"  重训次数：{rolling.get('n_folds', 0)} 折")
    
    print(f"\n{'='*100}\n")


def main():
    print(f"\n正在加载结果...")
    
    baseline = load_current_baseline()
    rolling = load_rolling_results()
    
    print_comparison(baseline, rolling)
    
    # 建议
    print(f"建议：")
    if rolling is None:
        print(f"  1. 先运行滚动回测：")
        print(f"     python3 v3/pipelines/rolling_backtest.py --start 2024-01-01 --end 2026-04-30")
    else:
        print(f"  1. ✅ 滚动回测已完成")
    
    print(f"  2. 对比 Ridge vs LightGBM：")
    print(f"     python3 v3/pipelines/rolling_backtest.py --model-type gbm")
    
    print(f"  3. 实验多周期标签：")
    print(f"     修改 v3/data/build_base_panel.py，添加 future_return_3d/5d")
    
    print(f"  4. 优化降噪层参数：")
    print(f"     --ema-halflife 3 --min-holding-days 5 --turnover-cap 0.3")
    
    print(f"\n详细文档：v3/ROLLING_BACKTEST_DESIGN.md")
    print(f"快速指南：v3/QUICK_FIX_GUIDE.md\n")


if __name__ == "__main__":
    main()
