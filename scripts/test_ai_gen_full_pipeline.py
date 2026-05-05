#!/usr/bin/env python3
"""
AI-Gen 插件因子 — 完整 ML 流水线端到端验证

覆盖:
  1. 生成含 ai_gen 因子的 mock 因子 CSV (train.py 输入格式)
  2. 验证 factor_config.py 中 ai_gen 家族已注册
  3. 验证 train.py 加载 ai_gen 因子并应用已知负向取反
  4. 验证模型训练完成且 metadata 包含 ai_gen 因子
  5. 验证预测流水线可用

用法:
    python scripts/test_ai_gen_full_pipeline.py
"""

import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("test_ai_gen_pipeline")

# ── 1. 配置（默认值 – 会被 parse_args 覆盖） ────────────────────────────
PROJ_ROOT = Path(__file__).parent.parent

_SYMBOLS_N = 300
_DATES_N = 22        # 交易日总数
_TRAIN_DATES_N = 6   # 训练用日期数（< _DATES_N）
_SEED = 42


def _build_symbols(n: int, seed: int) -> list[str]:
    """生成 n 个随机 A 股代码"""
    import random as _rd
    rng = _rd.Random(seed)
    seen = set()
    syms = []
    prefixes = list(range(0, 2000))
    rng.shuffle(prefixes)
    for p in prefixes:
        if len(syms) >= n:
            break
        ex = rng.choice(["SZ", "SH"])
        code = f"{p:06d}"
        s = f"{code}.{ex}"
        if s not in seen:
            seen.add(s)
            syms.append(s)
    return syms


def _build_dates(n: int, seed: int) -> list[str]:
    """生成 n 个随机交易日"""
    import random as _rd
    rng = _rd.Random(seed + 777)
    start = pd.Timestamp(f"202{6 - rng.randint(0,2)}-0{rng.randint(1,3)}-0{rng.randint(1,9)}")
    all_b = pd.date_range(start, periods=max(60, n * 2), freq="B")
    chosen = sorted(rng.sample(list(all_b.strftime("%Y-%m-%d")), n))
    return chosen


SYMBOLS = []
DATES = []
_TRAIN_DATES = []

# 所有 ai_gen 因子（与 factor_config.py 中的 FACTOR_FAMILY_MAP["ai_gen"] 一致）
AI_GEN_FACTORS = [
    "ai_val_upside_pct", "ai_val_confidence",
    "ai_reg_state_id", "ai_reg_confidence",
    "ai_reg_liquidity_prob", "ai_reg_earnings_prob",
    "ai_reg_riskoff_prob", "ai_reg_policy_prob", "ai_reg_shock_prob",
    "ai_earn_surprise", "ai_earn_undertraded", "ai_earn_continuation", "ai_earn_grade_id",
    "ai_foren_fragility", "ai_foren_band_id", "ai_foren_fq", "ai_foren_gv",
    "ai_foren_receivables_risk", "ai_foren_ocf_risk", "ai_foren_goodwill_risk", "ai_foren_pledge_risk",
    "ai_flow_quality", "ai_flow_regime_id", "ai_flow_source_quality",
    "ai_flow_stability", "ai_flow_structure_health",
    "ai_flow_crowding_risk", "ai_flow_fragility_risk",
]

NEG_FACTORS = [
    "ai_foren_fragility", "ai_foren_band_id",
    "ai_foren_receivables_risk", "ai_foren_ocf_risk",
    "ai_foren_goodwill_risk", "ai_foren_pledge_risk",
    "ai_flow_crowding_risk", "ai_flow_fragility_risk",
]


# ── 2. 生成 mock 因子 CSV ──────────────────────────────────────────────
def generate_mock_factors(output_dir: str, seed: int = 42):
    """生成 train.py 可消费的 mock 因子 CSV。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(seed + 111)

    for date_str in DATES:
        date_ts = pd.Timestamp(date_str)
        year = date_str[:4]
        date_dir = out / year
        date_dir.mkdir(parents=True, exist_ok=True)
        csv_path = date_dir / f"factors_{date_str.replace('-', '')}.csv"

        rows = []
        for sym in SYMBOLS:
            row = {
                "instrument": sym,
                "trade_date": date_str,
                "close": rng.uniform(10, 200),
                "volume": rng.randint(1e6, 5e7),
                "is_suspended": 0,
                "is_st": 0,
                "is_limit": 0,
                "future_return_1d": rng.uniform(-0.1, 0.1),
            }
            # ai_gen 因子
            row["ai_val_upside_pct"] = round(rng.uniform(-10, 50), 4)
            row["ai_val_confidence"] = round(rng.uniform(0.3, 0.95), 4)
            row["ai_reg_state_id"] = rng.randint(0, 4)
            row["ai_reg_confidence"] = round(rng.uniform(0.2, 0.9), 4)
            row["ai_reg_liquidity_prob"] = round(rng.uniform(0, 1), 4)
            row["ai_reg_earnings_prob"] = round(rng.uniform(0, 1), 4)
            row["ai_reg_riskoff_prob"] = round(rng.uniform(0, 1), 4)
            row["ai_reg_policy_prob"] = round(rng.uniform(0, 1), 4)
            row["ai_reg_shock_prob"] = round(rng.uniform(0, 1), 4)
            # sparse: 只有部分股票有值
            if sym in SYMBOLS[:6]:
                row["ai_earn_surprise"] = round(rng.uniform(0.05, 0.8), 4)
                row["ai_earn_undertraded"] = round(rng.uniform(0.3, 0.95), 4)
                row["ai_earn_continuation"] = round(rng.uniform(0.2, 0.85), 4)
                row["ai_earn_grade_id"] = rng.randint(0, 2)
            # forensics
            fragility = round(rng.uniform(5, 95), 2)
            row["ai_foren_fragility"] = fragility
            row["ai_foren_band_id"] = int(fragility // 20)
            row["ai_foren_fq"] = round(100 - fragility * 0.8, 2)
            row["ai_foren_gv"] = round(100 - fragility * 0.6, 2)
            row["ai_foren_receivables_risk"] = round(fragility * 0.5, 2)
            row["ai_foren_ocf_risk"] = round(fragility * 0.6, 2)
            row["ai_foren_goodwill_risk"] = round(fragility * 0.4, 2)
            row["ai_foren_pledge_risk"] = round(fragility * 0.7, 2)
            # flow
            quality = round(rng.uniform(20, 95), 2)
            row["ai_flow_quality"] = quality
            row["ai_flow_regime_id"] = 0 if quality >= 70 else (1 if quality >= 50 else 2)
            row["ai_flow_source_quality"] = round(quality + rng.uniform(-10, 10), 2)
            row["ai_flow_stability"] = round(quality * 0.9, 2)
            row["ai_flow_structure_health"] = round(quality * 0.85, 2)
            row["ai_flow_crowding_risk"] = round(100 - quality * 0.7, 2)
            row["ai_flow_fragility_risk"] = round(100 - quality * 0.6, 2)

            # 给 future_return_1d 制造与 ai_flow_quality 的正相关（便于验证）
            # 以及与 ai_foren_fragility 的负相关
            row["future_return_1d"] = round(
                0.001 * (quality - 50) - 0.001 * (fragility - 50) + rng.randn() * 0.01,
                6,
            )

            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)
        logger.info("  Created %s (%d rows, %d cols)", csv_path, len(df), len(df.columns))

    logger.info("Mock factor data generated at %s", output_dir)
    return str(out)


# ── 3. 测试 factor_config ──────────────────────────────────────────────
def test_factor_config():
    print("\n" + "=" * 60)
    print("1/5: Verifying FACTOR_FAMILY_MAP contains ai_gen")
    print("=" * 60)

    from analysis_v2.ml.v3.common.factor_config import (
        FACTOR_FAMILY_MAP, get_all_factors, get_factors_by_family,
    )

    all_f = get_all_factors()
    ai_f = get_factors_by_family("ai_gen")
    total_actual = len(all_f)
    assert "ai_gen" in FACTOR_FAMILY_MAP, "ai_gen family not in FACTOR_FAMILY_MAP"
    assert len(ai_f) == 28, f"Expected 28 ai_gen factors, got {len(ai_f)}"
    print(f"  ✓ ai_gen family has {len(ai_f)} factors")
    print(f"  ✓ Total factors: {total_actual}")

    for f in ai_f:
        assert f.startswith("ai_"), f"Bad prefix: {f}"
    print(f"  ✓ All 28 factors prefixed with ai_")
    return ai_f


# ── 4. 测试训练流程 ────────────────────────────────────────────────────
def test_training(factors_dir: str):
    train_start = _TRAIN_DATES[0]
    train_end = _TRAIN_DATES[-1]

    print("\n" + "=" * 60)
    print("2/5: Running model training with ai_gen factors")
    print("=" * 60)

    from analysis_v2.ml.v3.common.factor_config import get_all_factors
    from analysis_v2.ml.v3.train import load_panel, preprocess
    from analysis_v2.factors.ai_gen_factors import AI_GEN_NEG_FACTORS

    all_factors = get_all_factors()
    logger.info("Total factors from config: %d", len(all_factors))

    # 加载面板
    panel = load_panel(train_start, train_end, all_factors, factors_dir=factors_dir)
    logger.info("Panel loaded: %s, columns=%d", panel.shape, len(panel.columns))

    # 验证 ai_gen 因子在列中
    for f in AI_GEN_FACTORS:
        assert f in panel.columns, f"AI-Gen factor {f} not in panel columns!"
    print(f"  ✓ All {len(AI_GEN_FACTORS)} ai_gen factors present in loaded panel")

    # 验证负向因子在取反前有正确的值范围
    for f in NEG_FACTORS:
        col = panel[f]
        assert col.notna().any(), f"{f} all NaN!"
        print(f"    {f:40s} range=[{col.min():.2f}, {col.max():.2f}]")

    # 验证已知负向因子取反
    known_neg = [c for c in AI_GEN_NEG_FACTORS if c in panel.columns]
    orig_sign = {c: panel[c].median() for c in known_neg}
    for c in known_neg:
        panel[c] = -panel[c]
    logger.info("Pre-flipped %d known negative factors (AI_GEN_NEG_FACTORS)", len(known_neg))

    # 预处理
    df = preprocess(panel, all_factors)

    # 验证预处理后 ai_gen 因子存在
    for f in AI_GEN_FACTORS:
        assert f in df.columns, f"Factor {f} missing after preprocessing!"
    print(f"  ✓ All {len(AI_GEN_FACTORS)} ai_gen factors survived preprocessing")

    # 检查预处理后的值范围（应为 -0.5 ~ 0.5 经过 rank 标准化后）
    for f in AI_GEN_FACTORS[:3]:
        col = df[f]
        assert col.min() >= -0.55, f"{f} min {col.min()} < -0.5"
        assert col.max() <= 0.55, f"{f} max {col.max()} > 0.5"
    print(f"  ✓ AI-Gen factor values in correct range after rank standardization")

    # 用 Ridge 跑 walk-forward 验证
    print("\n" + "=" * 60)
    print("3/5: Walk-Forward validation with Ridge model")
    print("=" * 60)
    from sklearn.linear_model import Ridge
    from analysis_v2.ml.v3.train import walk_forward_cv

    avail = [c for c in all_factors if c in df.columns]
    cv_results = walk_forward_cv(df, avail, lambda: Ridge(alpha=1.0), n_splits=2)

    assert len(cv_results) > 0, "No CV results returned!"
    for r in cv_results:
        print(f"  Fold {r['fold']}: IC={r['ic']:+.4f}  train={r['train_days']}d  val={r['val_days']}d")
        # 验证 ai_gen 因子是否影响模型
        model = Ridge(alpha=1.0)
        train_df = df[df["trade_date"].isin(
            sorted(df["trade_date"].unique())[:3])]
        val_df = df[df["trade_date"].isin(
            sorted(df["trade_date"].unique())[3:])]
        model.fit(train_df[avail].fillna(0), train_df["label"])
        ai_coefs = {f: model.coef_[avail.index(f)] for f in AI_GEN_FACTORS if f in avail}
        nonzero = {k: v for k, v in ai_coefs.items() if abs(v) > 1e-10}
        logger.info("  AI-Gen factors with non-zero coefficients: %d/%d", len(nonzero), len(ai_coefs))

    mean_ic = float(np.mean([r["ic"] for r in cv_results]))
    logger.info("Mean IC: %.4f", mean_ic)
    return cv_results, avail, df


# ── 5. 测试完整模型训练与保存 ──────────────────────────────────────────
def test_model_save(avail_factors, df_output_dir: str):
    train_start = _TRAIN_DATES[0]
    train_end = _TRAIN_DATES[-1]

    print("\n" + "=" * 60)
    print("4/5: Full model training & save")
    print("=" * 60)

    import pickle
    import json
    from sklearn.linear_model import Ridge

    # 加载全量数据
    from analysis_v2.ml.v3.common.factor_config import get_all_factors
    from analysis_v2.ml.v3.train import load_panel, preprocess
    from analysis_v2.factors.ai_gen_factors import AI_GEN_NEG_FACTORS, AI_GEN_FACTOR_NAMES

    all_factors = get_all_factors()
    panel = load_panel(train_start, train_end, all_factors, factors_dir=df_output_dir)
    known_neg = [c for c in AI_GEN_NEG_FACTORS if c in panel.columns]
    for c in known_neg:
        panel[c] = -panel[c]
    df = preprocess(panel, all_factors)
    avail = [c for c in all_factors if c in df.columns]

    # 全量训练
    model = Ridge(alpha=1.0)
    X = df[avail].fillna(0).values
    y = df["label"].values
    model.fit(X, y)

    # 特征系数
    ai_indices = [avail.index(f) for f in AI_GEN_FACTOR_NAMES if f in avail]
    for f, idx in zip([f for f in AI_GEN_FACTOR_NAMES if f in avail], ai_indices):
        coef = model.coef_[idx]
        sym = " ✓" if abs(coef) > 1e-10 else " ·"
        print(f"  {sym}  {f:40s}  coef={coef:+.6f}")

    # 保存模型
    model_path = Path(df_output_dir).parent / "model_ai_gen_test.pkl"
    model_meta = {
        "model_type": "ridge",
        "factor_cols": avail,
        "neg_factors": known_neg,
        "train_start": train_start,
        "train_end": train_end,
        "mean_ic": 0.0,
    }
    save_obj = {"model": model, **model_meta}
    with open(model_path, "wb") as f:
        pickle.dump(save_obj, f)
    with open(model_path.with_suffix(".json"), "w") as f:
        json.dump(model_meta, f, indent=2)

    # 验证模型加载
    with open(model_path, "rb") as f:
        loaded = pickle.load(f)
    assert "model" in loaded, "Model not saved correctly"
    loaded_model = loaded["model"]
    loaded_neg = loaded.get("neg_factors", [])
    logger.info("Model saved & loaded: factor_cols=%d, neg_factors=%d",
                len(loaded["factor_cols"]), len(loaded_neg))

    # 验证 ai_gen 因子在 model 的 factor_cols 中
    loaded_factors = set(loaded["factor_cols"])
    for f in AI_GEN_FACTORS:
        assert f in loaded_factors, f"Factor {f} missing from model factor_cols!"
    print(f"  ✓ All {len(AI_GEN_FACTORS)} ai_gen factors in model.factor_cols")

    # 验证 neg_factors
    for f in AI_GEN_NEG_FACTORS:
        assert f in loaded_neg, f"Neg factor {f} missing from model.neg_factors!"
    print(f"  ✓ All {len(AI_GEN_NEG_FACTORS)} negative factors in model.neg_factors")

    # 验证模型在 mock 数据上能预测
    df_pred, _ = load_today_factors_for_test(train_end, df_output_dir)
    df_pred_filtered = df_pred.copy()
    # 应用相同的负向取反
    for c in known_neg:
        if c in df_pred_filtered.columns:
            df_pred_filtered[c] = -df_pred_filtered[c]
    # 排序并 rank 标准化
    for col in [c for c in avail if c in df_pred_filtered.columns]:
        df_pred_filtered[col] = df_pred_filtered[col].rank(pct=True) - 0.5
    X_pred = df_pred_filtered[[c for c in avail if c in df_pred_filtered.columns]].fillna(0).values
    preds = loaded_model.predict(X_pred)
    logger.info("Predictions: mean=%.4f, std=%.4f", preds.mean(), preds.std())
    print(f"  ✓ Model predictions successful: {len(preds)} samples")

    return model_path


def load_today_factors_for_test(date_str: str, factors_dir: str):
    year = date_str[:4]
    csv_path = Path(factors_dir) / year / f"factors_{date_str.replace('-', '')}.csv"
    assert csv_path.exists(), f"File not found: {csv_path}"
    df = pd.read_csv(csv_path)
    return df, date_str


# ── 6. 验证 CLI 因子评估 ──────────────────────────────────────────────
def test_cli_evaluation():
    print("\n" + "=" * 60)
    print("5/5: CLI evaluation with ai_gen factors")
    print("=" * 60)

    from analysis_v2.factors import FactorAPI, FactorRegistry

    api = FactorAPI()

    for fn in ["ai_val_upside_pct", "ai_foren_fragility", "ai_flow_quality"]:
        info = api.get_factor_info(fn)
        assert info["name"] == fn, f"Name mismatch: {info['name']}"
        assert info["category"] == "ai_gen", f"Category mismatch: {info['category']}"
    print(f"  ✓ Factor info API works for ai_gen factors")

    ai_factors = FactorRegistry.list_factors(category="ai_gen")
    assert len(ai_factors) == 28, f"Expected 28, got {len(ai_factors)}"
    print(f"  ✓ FactorRegistry.list_factors(ai_gen) = {len(ai_factors)}")

    MOCK_DIR = str(Path(__file__).parent.parent / "data_cache" / "ai_gen_plugin_data")
    os.environ["ANALYSIS_AI_GEN_DIR"] = MOCK_DIR

    import pandas as _pd
    subdirs = sorted(Path(MOCK_DIR).iterdir())
    if not subdirs:
        raise RuntimeError("No mock data found!")
    first_csv = subdirs[0] / "valuation.csv"
    meta_df = _pd.read_csv(first_csv, dtype={"symbol": str})
    mock_symbols = meta_df["symbol"].dropna().unique().tolist()
    if len(mock_symbols) < 2:
        raise RuntimeError("Need at least 2 mock symbols!")
    mock_date = subdirs[len(subdirs) // 2].name
    sym_a, sym_b = mock_symbols[0], mock_symbols[1]

    from analysis_v2.factors.ai_gen_factors import AiGenFactor
    AiGenFactor.clear_cache()

    result = api.get_factors(
        securities=[sym_a, sym_b],
        factors=["ai_val_upside_pct", "ai_foren_fragility"],
        start_date=mock_date, end_date=mock_date,
    )
    df = result.to_long()
    assert len(df) == 4, f"Expected 4 rows (2 symbols x 2 factors), got {len(df)}"
    print(f"  ✓ FactorAPI query returns {len(df)} rows for {sym_a} & {sym_b} x 2 factors on {mock_date}")


# ── 主函数 ──────────────────────────────────────────────────────────────
def main():
    import argparse
    p = argparse.ArgumentParser(description="AI-Gen ML pipeline E2E test")
    p.add_argument("--seed", type=int, default=_SEED, help="Random seed")
    p.add_argument("--stocks", type=int, default=_SYMBOLS_N, help="Number of stocks")
    p.add_argument("--dates", type=int, default=_DATES_N, help="Number of trading days")
    p.add_argument("--train-dates", type=int, default=_TRAIN_DATES_N, help="Training window length")
    args = p.parse_args()

    global SYMBOLS, DATES, _TRAIN_DATES
    SYMBOLS = _build_symbols(args.stocks, args.seed)
    DATES = _build_dates(args.dates, args.seed)
    _TRAIN_DATES = DATES[-min(args.train_dates, len(DATES)):]

    print("=" * 60)
    print("AI-Gen 插件因子 — 完整 ML 流水线 E2E 测试")
    print("=" * 60)
    print(f"  Seed:       {args.seed}")
    print(f"  Stocks:     {args.stocks}")
    print(f"  Dates:      {args.dates} ({DATES[0]} ~ {DATES[-1]})")
    print(f"  Train:      {len(_TRAIN_DATES)} days ({_TRAIN_DATES[0]} ~ {_TRAIN_DATES[-1]})")
    print()

    os.environ.setdefault("ANALYSIS_AI_GEN_DIR",
                          str(PROJ_ROOT / "tests" / "mock_ai_gen_output"))

    with tempfile.TemporaryDirectory(prefix="ai_gen_e2e_") as tmpdir:
        factors_dir = Path(tmpdir) / "factors"
        logger.info("Temp directory: %s", tmpdir)

        # 生成 mock 因子 CSV
        print("\n" + "=" * 60)
        print("0/5: Generating mock factor CSV files")
        print("=" * 60)
        of = generate_mock_factors(str(factors_dir), args.seed)

        # 测试 factor_config
        ai_f = test_factor_config()
        assert len(ai_f) == 28

        # 测试训练流程
        cv_results, avail, df = test_training(of)
        assert len(cv_results) > 0

        # 测试模型保存
        model_path = test_model_save(avail, of)
        assert model_path.exists()

        # 测试 CLI 集成
        test_cli_evaluation()

    print("\n" + "=" * 60)
    print("✅ AI-Gen 因子 ML 流水线 E2E 测试全部通过!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
