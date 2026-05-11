"""
预计算所有因子的 QualityGate 评估结果并缓存到 CSV。

生成的 CSV 替代旧版 factor_ic_2024.csv（单一 ICIR → 五维质量门禁）。

用法:
    python3 -m analysis_v2.ml.v3.scripts.compute_factor_quality_gate \\
        --start 2024-01-01 --end 2025-12-31

输出:
    data_cache/temp/v3/factor_quality_gate.csv
"""

from __future__ import annotations

import argparse
import logging
import time

import pandas as pd

from analysis_v2.ml.bridge_quality import cache_factor_quality_gate
from analysis_v2.ml.v3.ml.train_daily_model import load_panel, preprocess

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("compute_factor_quality_gate")

FACTORS_DIR = "data_cache/ml_data/factors"
OUTPUT_DIR = "data_cache/temp/v3"


def main():
    p = argparse.ArgumentParser(description="预计算所有因子的 QualityGate 评估结果")
    p.add_argument("--start", default="2024-01-01", help="数据起始日期")
    p.add_argument("--end", default="2025-12-31", help="数据结束日期")
    p.add_argument("--min-score", type=float, default=40.0, help="最低综合得分")
    p.add_argument(
        "--output",
        default=f"{OUTPUT_DIR}/factor_quality_gate.csv",
        help="输出 CSV 路径",
    )
    args = p.parse_args()

    # 加载所有因子
    from analysis_v2.ml.v3.common.factor_config import get_all_factors

    all_factors = get_all_factors()
    logger.info("加载因子列表: %d 个", len(all_factors))

    # 加载数据
    print(f"\n[1/3] 加载面板数据 ({args.start} ~ {args.end})...")
    t0 = time.time()
    panel = load_panel(args.start, args.end, all_factors, factors_dir=FACTORS_DIR)
    print(f"    面板 shape={panel.shape}, 耗时={time.time() - t0:.1f}s")

    # 预处理
    print("\n[2/3] 预处理...")
    t0 = time.time()
    df = preprocess(panel, all_factors)
    available = [c for c in all_factors if c in df.columns]
    print(
        f"    有效因子: {len(available)}/{len(all_factors)}, 耗时={time.time() - t0:.1f}s"
    )

    # QualityGate 评估
    print(f"\n[3/3] QualityGate 评估 ({len(available)} 个因子)...")
    t0 = time.time()

    # 准备标签列
    if "label" not in df.columns:
        df["label"] = df.groupby("trade_date")["future_return_1d"].transform(
            lambda s: s.rank(pct=True) - 0.5
        )

    output_path = cache_factor_quality_gate(
        df=df,
        factor_names=available,
        output_path=args.output,
        min_score=args.min_score,
        verbose=True,
    )
    print(f"    耗时={time.time() - t0:.1f}s")
    print(f"\n结果已保存: {output_path}")
    print("  训练脚本将自动从此文件读取 QualityGate 筛选结果。")

    # 加载结果并打印概况
    qg_df = pd.read_csv(output_path)
    print("\n  概况:")
    print(f"    总因子: {len(qg_df)}")
    print(
        f"    通过 (score >= {args.min_score}): "
        f"{len(qg_df[qg_df['score'] >= args.min_score])}"
    )
    print(f"    负向因子: {len(qg_df[qg_df['is_neg'] == True])}")
    print(f"    状态分布: {qg_df['status'].value_counts().to_dict()}")
    print(f"    平均得分: {qg_df['score'].mean():.1f}")
    return output_path


if __name__ == "__main__":
    main()
