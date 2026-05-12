"""实验 2 快速运行 — 仅 2026 数据 + 扩展 FAMILY_MAP。

用法:
    uv run python scripts/debug/run_exp2_2026.py
"""

from __future__ import annotations

import logging
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("exp2")

from analysis_v2.ml.v2.data.pit_panel import load_self_factor
from analysis_v2.ml.v2.pipeline import PipelineConfig, WeakFactorPipelineV2
from scripts.debug.experimental_family_map import build_experimental_family_map

# 1. 加载数据（全量，然后过滤 2026）
logger.info("加载自建因子...")
df = load_self_factor(
    path="data_cache/factors",
    col_mapping={"symbol": "stock_id"},
    date_dir_format=True,
)
logger.info("全量数据: %s", df.shape)

# 2. 过滤 2026
df["date"] = pd.to_datetime(df["date"])
df_2026 = df[df["date"] >= "2026-01-01"].copy()
logger.info("2026 数据: %s", df_2026.shape)

# 3. 剔除高缺失列
nan_pct = df_2026.isna().mean()
good_cols = nan_pct[nan_pct < 0.80].index.tolist()
essential = {"stock_id", "date", "pchg", "close"}
factor_cols = [c for c in good_cols if c not in essential]
essential_cols = [c for c in good_cols if c in essential]
df_trimmed = df_2026[essential_cols + factor_cols].copy()

# 剔除单一值列
drop_cols = [c for c in factor_cols if df_trimmed[c].nunique() <= 1]
if drop_cols:
    df_trimmed = df_trimmed.drop(columns=drop_cols)
    factor_cols = [c for c in factor_cols if c not in drop_cols]
    logger.info("剔除 %d 个单一值列", len(drop_cols))

logger.info("最终数据: %s, %d 因子列", df_trimmed.shape, len(factor_cols))

# 4. 构建扩展 FAMILY_MAP
new_map = build_experimental_family_map(factor_cols)

# 打印分布
print()
print("=" * 60)
print(f"扩展 FAMILY_MAP 分布（{len(factor_cols)} 列）")
print("=" * 60)
for family in ["basics", "emotion", "growth", "momentum", "pershare", "quality", "risk", "style", "technical"]:
    count = len(new_map.get(family, []))
    pct = count / len(factor_cols) * 100
    print(f"  {family:<12} {count:>4}  ({pct:.1f}%)")
print(f"  {'总计':<12} {len(factor_cols):>4}")

# 5. 运行 pipeline
config = PipelineConfig(
    factor_source="self",
    self_factor_path="data_cache/factors",
    self_factor_col_mapping={"symbol": "stock_id"},
    self_factor_date_dir=True,
    preloaded_df=df_trimmed,
    new_stock_cooldown_days=5,
    holdout_periods=4,
    intra_family_method="equal_rank",
)
config.use_family_map = deepcopy(new_map)
for family in config.use_family_map:
    config.use_family_map[family] = [c for c in config.use_family_map[family] if c in df_trimmed.columns]

logger.info("启动 pipeline（扩展 MAP, 仅 2026）...")
pipeline = WeakFactorPipelineV2(config)
result = pipeline.run(use_holdout=False)

# 6. 摘要
oof = result["oof_predictions"]
weights = result["weights"]
beta = result.get("family_beta", {})
if not isinstance(beta, dict) and hasattr(beta, "to_dict"):
    beta = beta.to_dict()

print()
print("=" * 60)
print("扩展 MAP + 2026 结果")
print("=" * 60)
print(f"预测数: {len(oof)}")
print(f"再平衡日: {len(weights)}")
if beta:
    print(f"家族 β:")
    for f, b in sorted(beta.items(), key=lambda x: -abs(x[1]))[:5]:
        print(f"  {f}: {b:+.4f}")
    print(f"  ({len(beta)} 个家族)")
print("=" * 60)
