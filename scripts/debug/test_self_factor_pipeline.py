"""测试自建因子 + pipeline 流程"""

import logging

from analysis_v2.ml.v2.data.pit_panel import load_self_factor
from analysis_v2.ml.v2.pipeline import PipelineConfig, WeakFactorPipelineV2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

print("=" * 60)
print("测试 1: load_self_factor")
print("=" * 60)

config = PipelineConfig()
df = load_self_factor(
    path="data_cache/factors/2026",
    col_mapping=None,
    date_dir_format=True,
)
print(f"加载完成: shape={df.shape}")
print(f"列数: {len(df.columns)}")
print(f"close 非空: {df['close'].notna().sum()}/{len(df)}")
print(f"pchg 非空: {df['pchg'].notna().sum()}/{len(df)}")
print(f"date range: {df['date'].min()} ~ {df['date'].max()}")
print(f"stock_id samples: {df['stock_id'].unique()[:5].tolist()}")

print("\n" + "=" * 60)
print("测试 2: WeakFactorPipelineV2")
print("=" * 60)

config = PipelineConfig(
    factor_source="self",
    self_factor_path="data_cache/factors/2026",
    self_factor_date_dir=True,
)
pipeline = WeakFactorPipelineV2(config)

print("开始运行 pipeline...")
result = pipeline.run()

print("\n" + "=" * 60)
print("Pipeline 运行结果")
print("=" * 60)
print(f"oof_predictions: {len(result.get('oof_predictions', []))} 行")
print(f"weights: {len(result.get('weights', []))} 个日期")
print(f"family_scores columns: {result.get('family_scores', []).columns.tolist()}")
