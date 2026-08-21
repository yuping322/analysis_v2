"""GRU vs LightGBM/Ridge on the same walk-forward split — T8 判据 5。

可重复运行的对比评估脚本（不是一次性检查）：在同一份合成 (date x symbol)
因子面板 + 前瞻收益标签上，用同一个 ``WalkForwardConfig``
（``ml/pipelines/walk_forward.py``）切出完全相同的 train/test 日期边界，
分别跑 ridge / lightgbm（走 ``WalkForwardTrainer.run`` 的原生 2D 路径）与
gru（用 ``panel_to_sequence`` 构造 3D 序列，按同一批日期边界切分），
用同一个 IC 计算函数
（``WalkForwardTrainer._cross_sectional_ic``，与 ``core/ic_core.py`` 同源，
见 ``tests/test_architecture.py::test_no_new_spearmanr_ic`` 的
allowlist）算每个 fold 的 IC 序列。多个随机种子跑完后报告 IC 的
均值 ± 标准差——单次结果不作数。

默认用小规模合成数据（沙箱可能没有真实行情/无 GPU），可通过参数放大规模。
本脚本不写任何生产数据，只在 ``--output`` 指定时把 IC 对比表落到
``data_cache/temp/evaluation/``（默认目录）。

Usage:
    uv run python3 scripts/eval_dl_vs_tree_walkforward.py
    uv run python3 scripts/eval_dl_vs_tree_walkforward.py --seeds 5 --n-dates 300
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.exceptions import ModelBackendUnavailable
from analysis_v2.ml.contracts import EstimatorSpec
from analysis_v2.ml.models.factory import build_estimator
from analysis_v2.ml.models.torch_backend.panel import panel_to_sequence
from analysis_v2.ml.pipelines.walk_forward import WalkForwardConfig, WalkForwardTrainer

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger("eval_dl_vs_tree_walkforward")


def _synthetic_panels(
    n_dates: int, n_symbols: int, n_factors: int, seed: int
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """合成因子面板 + 前瞻收益标签：标签只依赖 factor_0 + 噪声。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    symbols = [f"SYM{i:04d}" for i in range(n_symbols)]

    panels = {
        f"factor_{i}": pd.DataFrame(
            rng.standard_normal((n_dates, n_symbols)), index=dates, columns=symbols
        )
        for i in range(n_factors)
    }
    signal = 0.5 * panels["factor_0"].to_numpy()
    noise = rng.standard_normal((n_dates, n_symbols)) * 1.5
    label_panel = pd.DataFrame(signal + noise, index=dates, columns=symbols)
    return panels, label_panel


def _flat_df(
    panels: dict[str, pd.DataFrame], label_panel: pd.DataFrame
) -> pd.DataFrame:
    """WalkForwardTrainer.run 需要的长表：trade_date, symbol, <factors>, label。"""
    factor_names = list(panels.keys())
    frames = [
        panels[name].stack().rename(name)  # noqa: PD013 — wide->long, not a melt fit
        for name in factor_names
    ]
    label = label_panel.stack().rename("label")  # noqa: PD013
    df: pd.DataFrame = pd.concat([*frames, label], axis=1).reset_index()
    df.columns = ["trade_date", "symbol", *factor_names, "label"]
    return df


def _tree_ic_by_fold(
    df: pd.DataFrame,
    config: WalkForwardConfig,
    kind: Literal["ridge", "lightgbm"],
    seed: int,
) -> list[pd.Series]:
    factor_names = [c for c in df.columns if c.startswith("factor_")]
    trainer = WalkForwardTrainer(config)
    spec = EstimatorSpec(kind=kind, random_seed=seed)
    results = trainer.run(
        df,
        model_factory=lambda: build_estimator(spec),
        features=factor_names,
        label="label",
        date_col="trade_date",
    )
    return [r.ic_series for r in results]


def _gru_ic_by_fold(
    panels: dict[str, pd.DataFrame],
    label_panel: pd.DataFrame,
    dates: list,
    config: WalkForwardConfig,
    lookback: int,
    seed: int,
) -> list[pd.Series]:
    """与树模型完全相同的 fold 边界（复用 WalkForwardTrainer._make_splits），
    但用 3D 序列样本训练 GRU，最后仍用 WalkForwardTrainer._cross_sectional_ic
    这同一个 IC 核算 IC 序列——保证判据 5 要求的"同口径可比"。
    """
    x, index = panel_to_sequence(panels, lookback)
    label_flat = label_panel.stack()  # noqa: PD013
    label_flat.index.names = ["date", "symbol"]
    y = label_flat.reindex(index).to_numpy()

    valid = np.isfinite(y) & np.isfinite(x).all(axis=(1, 2))
    x, y, index = x[valid], y[valid], index[valid]
    sample_dates = index.get_level_values("date")

    trainer = WalkForwardTrainer(config)
    splits = trainer._make_splits(dates)

    ic_series_list: list[pd.Series] = []
    spec = EstimatorSpec(kind="gru", random_seed=seed)
    for train_dates, test_dates in splits:
        train_mask = sample_dates.isin(train_dates)
        test_mask = sample_dates.isin(test_dates)
        if train_mask.sum() < 50 or test_mask.sum() < 5:
            continue

        model = build_estimator(spec)
        model.fit(x[train_mask], y[train_mask])
        y_pred = model.predict(x[test_mask])

        test_index = index[test_mask]
        pred_df = pd.DataFrame(
            {"y_pred": y_pred, "label": y[test_mask]},
            index=test_index,
        ).reset_index()
        ic_series = trainer._cross_sectional_ic(pred_df, "label", "date")
        ic_series_list.append(ic_series)
    return ic_series_list


def run_comparison(
    n_dates: int = 200,
    n_symbols: int = 80,
    n_factors: int = 5,
    lookback: int = 5,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, dict[str, float]]:
    config = WalkForwardConfig(
        strategy="expanding",
        n_splits=3,
        train_size=0.6,
        step_size=0.1,
        min_train_dates=40,
    )

    per_model_ic_means: dict[str, list[float]] = {
        "ridge": [],
        "lightgbm": [],
        "gru": [],
    }
    gru_available = True

    for seed in seeds:
        panels, label_panel = _synthetic_panels(n_dates, n_symbols, n_factors, seed)
        dates = sorted(panels["factor_0"].index.tolist())
        df = _flat_df(panels, label_panel)

        for kind in ("ridge", "lightgbm"):
            ic_series_list = _tree_ic_by_fold(df, config, kind, seed)
            all_ic = (
                pd.concat(ic_series_list) if ic_series_list else pd.Series(dtype=float)
            )
            if len(all_ic):
                per_model_ic_means[kind].append(float(all_ic.mean()))

        if gru_available:
            try:
                ic_series_list = _gru_ic_by_fold(
                    panels, label_panel, dates, config, lookback, seed
                )
            except ModelBackendUnavailable as exc:
                logger.warning("gru unavailable, skipping DL arm: %s", exc)
                gru_available = False
                continue
            all_ic = (
                pd.concat(ic_series_list) if ic_series_list else pd.Series(dtype=float)
            )
            if len(all_ic):
                per_model_ic_means["gru"].append(float(all_ic.mean()))

    report: dict[str, dict[str, float]] = {}
    for kind, values in per_model_ic_means.items():
        if not values:
            continue
        arr = np.array(values, dtype=np.float64)
        report[kind] = {
            "ic_mean": float(arr.mean()),
            "ic_std": float(arr.std(ddof=0)),
            "n_seeds": len(arr),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-dates", type=int, default=200)
    parser.add_argument("--n-symbols", type=int, default=80)
    parser.add_argument("--n-factors", type=int, default=5)
    parser.add_argument("--lookback", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3, help="number of random seeds")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="optional path to write the IC comparison table as JSON "
        "(default: data_cache/temp/evaluation/dl_vs_tree_ic.json)",
    )
    args = parser.parse_args()

    seeds = tuple(range(args.seeds))
    report = run_comparison(
        n_dates=args.n_dates,
        n_symbols=args.n_symbols,
        n_factors=args.n_factors,
        lookback=args.lookback,
        seeds=seeds,
    )

    print("\n=== IC comparison (mean ± std across seeds) ===")
    for kind, stats in report.items():
        print(
            f"  {kind:<10s} IC_mean={stats['ic_mean']:+.4f}  "
            f"IC_std={stats['ic_std']:.4f}  n_seeds={stats['n_seeds']}"
        )
    if "gru" not in report:
        print("  gru        skipped (torch unavailable — see ModelBackendUnavailable)")
    print()

    output_path = (
        Path(args.output) if args.output else TEMP_EVALUATION_DIR / "dl_vs_tree_ic.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Written: {output_path}")


if __name__ == "__main__":
    main()
