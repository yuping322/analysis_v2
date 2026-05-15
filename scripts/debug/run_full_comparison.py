"""全量对比实验：原始 MAP vs 扩展 MAP + 4 种组内方法。

实验 D (2026-only, 4 方法对比):
  - equal_rank, ridge, pc1, stack

实验 E (2022-2026 全量, equal_rank):
  - 原始 MAP (260 列) vs 扩展 MAP (1410 列)

用法:
    uv run python scripts/debug/run_full_comparison.py              # 完整运行
    uv run python scripts/debug/run_full_comparison.py --quick      # 仅 2026-only
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from copy import deepcopy
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("full_comparison")

from analysis_v2.ml.v2.family.family_map import (
    FAMILY_MAP as ORIGINAL_MAP,
)
from analysis_v2.ml.v2.family.family_map import (
    build_auto_family_map,
    merge_family_maps,
)

from analysis_v2.ml.v2.data.pit_panel import load_self_factor
from analysis_v2.ml.v2.pipeline import PipelineConfig, WeakFactorPipelineV2


def load_data(year_filter: str | None = None):
    """加载数据，可选只加载某年之后的数据"""
    logger.info("加载自建因子...")
    df = load_self_factor(
        path="data_cache/factors",
        col_mapping={"symbol": "stock_id"},
        date_dir_format=True,
    )
    logger.info("全量数据: %s", df.shape)

    if year_filter:
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= year_filter].copy()
        logger.info("过滤后 (%s): %s", year_filter, df.shape)

    # 剔除高缺失列
    nan_pct = df.isna().mean()
    good_cols = nan_pct[nan_pct < 0.80].index.tolist()
    essential = {"stock_id", "date", "pchg", "close"}
    factor_cols = [c for c in good_cols if c not in essential]
    essential_cols = [c for c in good_cols if c in essential]
    df_trimmed = df[essential_cols + factor_cols].copy()

    # 剔除单一值列
    drop_cols = [c for c in factor_cols if df_trimmed[c].nunique() <= 1]
    if drop_cols:
        df_trimmed = df_trimmed.drop(columns=drop_cols)
        factor_cols = [c for c in factor_cols if c not in drop_cols]
        logger.info("剔除 %d 个单一值列, 剩余 %d 因子列", len(drop_cols), len(factor_cols))

    logger.info("最终数据: %s, %d 因子列", df_trimmed.shape, len(factor_cols))
    return df_trimmed, factor_cols


def build_expanded_map(factor_cols: list[str]) -> dict:
    """构建扩展 MAP（原始 MAP + 自动分类）"""
    auto_map = build_auto_family_map(factor_cols)
    expanded = merge_family_maps(ORIGINAL_MAP, auto_map)
    # 只保留存在于 factor_cols 中的列
    for family in expanded:
        expanded[family] = [c for c in expanded[family] if c in factor_cols]
    logger.info("扩展 MAP 分布:")
    for family in sorted(expanded.keys()):
        logger.info("  %s: %d", family, len(expanded[family]))
    return expanded


def run_pipeline(df, factor_cols, family_map, method: str, label: str) -> dict:
    """运行单次 pipeline"""
    config = PipelineConfig(
        factor_source="self",
        self_factor_path="data_cache/factors",
        self_factor_col_mapping={"symbol": "stock_id"},
        self_factor_date_dir=True,
        preloaded_df=df,
        new_stock_cooldown_days=5,
        holdout_periods=4,
        intra_family_method=method,
        max_pca_features=100,  # 大族自动 PCA 降维
        preprocess_batch_size=100,  # L1 分块
    )
    config.use_family_map = deepcopy(family_map)

    logger.info("=" * 60)
    logger.info("运行: %s (method=%s, %d 因子列)", label, method, len(factor_cols))
    logger.info("=" * 60)

    pipeline = WeakFactorPipelineV2(config)
    t0 = time.time()
    result = pipeline.run(use_holdout=False)
    elapsed = time.time() - t0

    oof = result.get("oof_predictions", pd.Series(dtype=float))
    beta = result.get("family_beta", {})
    if not isinstance(beta, dict) and hasattr(beta, "to_dict"):
        beta = beta.to_dict()

    logger.info("%s 完成: %.1fs, 预测=%d", label, elapsed, len(oof))
    if beta:
        logger.info("  家族 β (top):")
        for f, b in sorted(beta.items(), key=lambda x: -abs(x[1]))[:5]:
            logger.info("    %s: %+.4f", f, b)

    return {
        "label": label,
        "method": method,
        "time": elapsed,
        "n_predictions": len(oof),
        "family_beta": beta,
        "result": result,
    }


def experiment_d(df_2026, factor_cols, expanded_map):
    """实验 D: 4 种组内方法在 2026-only 对比"""
    logger.info("\n" + "=" * 70)
    logger.info("实验 D: 2026-only, 4 方法对比")
    logger.info("=" * 70)

    methods = ["equal_rank", "ridge", "pc1", "stack"]
    results = []

    for method in methods:
        try:
            r = run_pipeline(df_2026, factor_cols, expanded_map, method,
                             f"扩展MAP+{method}")
            results.append(r)
        except Exception as e:
            logger.error("方法 %s 失败: %s", method, e, exc_info=True)

    # 打印对比表
    print("\n" + "=" * 60)
    print("实验 D 对比汇总")
    print("=" * 60)
    print(f"{'方法':<15} {'耗时(s)':>8} {'预测数':>8} {'家族数':>8}")
    print("-" * 60)
    for r in results:
        print(f"{r['label']:<15} {r['time']:>8.1f} {r['n_predictions']:>8} {len(r['family_beta']):>8}")
    print("=" * 60)
    return results


def experiment_e(df_all, factor_cols, original_map, expanded_map):
    """实验 E: 全量 2022-2026 对比"""
    logger.info("\n" + "=" * 70)
    logger.info("实验 E: 全量 2022-2026 对比")
    logger.info("=" * 70)

    results = []

    # A: 原始 MAP + equal_rank
    r = run_pipeline(df_all, factor_cols, original_map, "equal_rank",
                     "原始MAP+equal_rank")
    results.append(r)

    # B: 扩展 MAP + equal_rank
    r = run_pipeline(df_all, factor_cols, expanded_map, "equal_rank",
                     "扩展MAP+equal_rank")
    results.append(r)

    # C: 扩展 MAP + stack
    r = run_pipeline(df_all, factor_cols, expanded_map, "stack",
                     "扩展MAP+stack")
    results.append(r)

    # 打印对比表
    print("\n" + "=" * 60)
    print("实验 E 对比汇总")
    print("=" * 60)
    print(f"{'实验':<25} {'耗时(s)':>8} {'预测数':>8} {'家族数':>8}")
    print("-" * 60)
    for r in results:
        top_beta = ""
        if r["family_beta"]:
            top = sorted(r["family_beta"].items(), key=lambda x: -abs(x[1]))[:3]
            top_beta = " ".join(f"{f}{b:+.3f}" for f, b in top)
        print(f"{r['label']:<25} {r['time']:>8.1f} {r['n_predictions']:>8} {len(r['family_beta']):>8}  {top_beta}")
    print("=" * 60)
    return results


def main():
    parser = argparse.ArgumentParser(description="全量对比实验")
    parser.add_argument("--quick", action="store_true", help="仅运行 2026-only 实验")
    parser.add_argument("--exp-e-only", action="store_true", help="仅运行全量对比")
    args = parser.parse_args()

    # 加载 2026-only 数据
    df_2026, factor_cols_2026 = load_data(year_filter="2026-01-01")
    expanded_map_2026 = build_expanded_map(factor_cols_2026)

    if not args.exp_e_only:
        experiment_d(df_2026, factor_cols_2026, expanded_map_2026)

    if not args.quick:
        # 加载全量数据
        df_all, factor_cols_all = load_data()
        original_map = {f: list(ORIGINAL_MAP[f]) for f in ORIGINAL_MAP}
        expanded_map_all = build_expanded_map(factor_cols_all)
        experiment_e(df_all, factor_cols_all, original_map, expanded_map_all)

    logger.info("\n全部实验完成 ✓")


if __name__ == "__main__":
    main()
