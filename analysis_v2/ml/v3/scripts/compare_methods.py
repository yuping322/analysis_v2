"""
对比脚本：支持多周期标签和模型类型对比

用法：
    cd autoresearch_ml_joinquant_factor_v2
    python3 v3/scripts/compare_methods.py

    # 多周期标签对比
    python3 v3/scripts/compare_methods.py --horizons 1,3,5

    # 模型类型对比
    python3 v3/scripts/compare_methods.py --models ridge,lightgbm

    # 综合对比
    python3 v3/scripts/compare_methods.py --horizons 1,5 --models ridge,lightgbm
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT

_OUTPUT_V3 = PROJECT_ROOT / "output" / "v3"
ROLLING_BACKTEST_DIR = CACHE_DIR / "temp" / "v3" / "rolling_backtest"


def parse_args():
    p = argparse.ArgumentParser(description="对比脚本：支持多周期标签和模型类型对比")
    p.add_argument(
        "--horizons", type=str, default=None, help="多周期标签，逗号分隔，如 '1,3,5'"
    )
    p.add_argument(
        "--models",
        type=str,
        default=None,
        help="模型类型，逗号分隔，如 'ridge,lightgbm'",
    )
    p.add_argument("--start", default="2024-01-01", help="回测起始日期")
    p.add_argument("--end", default="2026-04-30", help="回测结束日期")
    p.add_argument(
        "--run-backtest",
        action="store_true",
        help="运行回测后再对比（默认只读取已有结果）",
    )
    return p.parse_args()


def get_latest_summary():
    """获取最新的滚动回测摘要文件。"""
    if not ROLLING_BACKTEST_DIR.exists():
        return None
    summary_files = sorted(ROLLING_BACKTEST_DIR.glob("rolling_summary_*.json"))
    if not summary_files:
        return None
    return summary_files[-1]


def load_summary(path: Path) -> dict:
    """加载摘要文件。"""
    with open(path) as f:
        return json.load(f)


def extract_metrics(summary: dict) -> dict:
    """从摘要中提取关键指标。"""
    metrics = summary.get("overall_metrics", {})
    ic_stats = summary.get("ic_stats", {})
    args = summary.get("args", {})
    folds = summary.get("folds", [])

    # 计算平均因子数
    avg_factors = sum(f.get("n_factors", 0) for f in folds) / len(folds) if folds else 0

    return {
        "method": f"{args.get('model_type', 'unknown')}",
        "label_horizon": args.get("label_horizon", 1),
        "period": f"{args.get('start', 'N/A')} ~ {args.get('end', 'N/A')}",
        "annual_return": metrics.get("annual_return", 0) * 100,
        "sharpe_ratio": metrics.get("sharpe_ratio", 0),
        "max_drawdown": metrics.get("max_drawdown", 0) * 100,
        "avg_turnover": metrics.get("avg_turnover", 0) * 100,
        "mean_ic": ic_stats.get("mean", 0),
        "ic_ir": ic_stats.get("ir", 0),
        "ic_positive_rate": ic_stats.get("positive_rate", 0) * 100,
        "n_folds": len(folds),
        "avg_factors": avg_factors,
    }


def load_existing_results(
    horizon: int | None = None, model_type: str | None = None
) -> list[dict]:
    """加载已有结果。"""
    if not ROLLING_BACKTEST_DIR.exists():
        return []

    results = []
    for summary_file in ROLLING_BACKTEST_DIR.glob("rolling_summary_*.json"):
        summary = load_summary(summary_file)
        args = summary.get("args", {})

        # 按标签周期和模型类型过滤
        if horizon is not None and args.get("label_horizon") != horizon:
            continue
        if model_type is not None and args.get("model_type") != model_type:
            continue

        metrics = extract_metrics(summary)
        results.append(metrics)

    return results


def run_backtest(horizon: int, model_type: str, start: str, end: str) -> dict | None:
    """运行单次回测。"""
    cmd = [
        sys.executable,
        "v3/pipelines/rolling_backtest.py",
        "--start",
        start,
        "--end",
        end,
        "--label-horizon",
        str(horizon),
        "--model-type",
        model_type,
    ]

    print(f"\n运行回测: horizon={horizon}, model={model_type}")
    try:
        result = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=600
        )
        if result.returncode != 0:
            print(f"回测失败: {result.stderr}")
            return None

        summary_file = get_latest_summary()
        if summary_file:
            return extract_metrics(load_summary(summary_file))
    except subprocess.TimeoutExpired:
        print("回测超时")
    except Exception as e:
        print(f"回测异常: {e}")

    return None


def print_comparison_table(results: list[dict]):
    """打印对比表格。"""
    if not results:
        print("⚠️  无可用结果")
        return

    # 按标签周期和模型类型排序
    results_sorted = sorted(results, key=lambda x: (x["label_horizon"], x["method"]))

    print(f"\n{'=' * 120}")
    print("方法对比结果")
    print(f"{'=' * 120}\n")

    # 表头
    print(
        f"{'标签周期':<10} {'模型':<10} {'年化收益':>10} {'Sharpe':>8} {'最大回撤':>10} "
        f"{'日均换手':>10} {'均值IC':>8} {'IC-IR':>8} {'IC正比率':>10} {'因子数':>8}"
    )
    print(f"{'-' * 120}")

    # 数据行
    for r in results_sorted:
        print(
            f"{r['label_horizon']}日{'':<6} {r['method']:<10} "
            f"{r['annual_return']:>9.2f}% {r['sharpe_ratio']:>8.2f} "
            f"{r['max_drawdown']:>9.2f}% {r['avg_turnover']:>9.2f}% "
            f"{r['mean_ic']:>8.4f} {r['ic_ir']:>8.2f} "
            f"{r['ic_positive_rate']:>9.1f}% {r['avg_factors']:>8.0f}"
        )

    print(f"{'-' * 120}\n")


def print_horizon_comparison(results: list[dict]):
    """打印标签周期对比（固定模型）。"""
    if not results:
        return

    print("\n标签周期对比（同一模型）：")
    print(f"{'标签周期':<10} {'年化收益':>10} {'Sharpe':>8} {'均值IC':>8} {'IC-IR':>8}")
    print(f"{'-' * 50}")

    for r in sorted(results, key=lambda x: x["label_horizon"]):
        print(
            f"{r['label_horizon']}日{'':<6} "
            f"{r['annual_return']:>9.2f}% {r['sharpe_ratio']:>8.2f} "
            f"{r['mean_ic']:>8.4f} {r['ic_ir']:>8.2f}"
        )

    print(f"{'-' * 50}\n")


def print_model_comparison(results: list[dict]):
    """打印模型对比（固定标签周期）。"""
    if not results:
        return

    print("\n模型对比（同一标签周期）：")
    print(f"{'模型':<12} {'年化收益':>10} {'Sharpe':>8} {'均值IC':>8} {'IC-IR':>8}")
    print(f"{'-' * 50}")

    for r in sorted(results, key=lambda x: x["mean_ic"], reverse=True):
        print(
            f"{r['method']:<12} "
            f"{r['annual_return']:>9.2f}% {r['sharpe_ratio']:>8.2f} "
            f"{r['mean_ic']:>8.4f} {r['ic_ir']:>8.2f}"
        )

    print(f"{'-' * 50}\n")


def main():
    args = parse_args()

    # 解析参数
    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else [1]
    models = args.models.split(",") if args.models else ["ridge"]

    print(f"\n{'=' * 80}")
    print("v3 对比实验")
    print(f"{'=' * 80}")
    print(f"标签周期: {horizons}")
    print(f"模型类型: {models}")
    print(f"回测区间: {args.start} ~ {args.end}")

    # 加载或运行回测
    all_results = []

    for horizon in horizons:
        for model_type in models:
            # 尝试加载已有结果
            existing = load_existing_results(horizon=horizon, model_type=model_type)
            if existing:
                all_results.extend(existing)
                print(f"\n✓ 加载已有结果: horizon={horizon}, model={model_type}")
            elif args.run_backtest:
                # 运行回测
                result = run_backtest(horizon, model_type, args.start, args.end)
                if result:
                    all_results.append(result)
            else:
                print(f"\n⚠️  未找到结果: horizon={horizon}, model={model_type}")
                print(
                    f"   运行: python3 v3/pipelines/rolling_backtest.py --label-horizon {horizon} --model-type {model_type}"
                )

    # 打印对比结果
    if all_results:
        print_comparison_table(all_results)
        print_horizon_comparison(all_results)
        print_model_comparison(all_results)

        # 建议
        print("\n建议：")
        best_ic = max(all_results, key=lambda x: x["mean_ic"], default=None)
        if best_ic:
            print(
                f"  当前最佳 IC: horizon={best_ic['label_horizon']}日, model={best_ic['method']}, IC={best_ic['mean_ic']:.4f}"
            )

        print("\n  运行综合对比:")
        print(
            "    python3 v3/scripts/compare_methods.py --horizons 1,3,5 --models ridge,lightgbm --run-backtest"
        )
    else:
        print("\n⚠️  无可用结果，请先运行回测")
        print("\n  运行示例:")
        print(
            f"    python3 v3/pipelines/rolling_backtest.py --start {args.start} --end {args.end} --label-horizon 1 --model-type ridge"
        )
        print(
            f"    python3 v3/pipelines/rolling_backtest.py --start {args.start} --end {args.end} --label-horizon 5 --model-type ridge"
        )


if __name__ == "__main__":
    main()
