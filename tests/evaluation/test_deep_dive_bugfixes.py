"""Bug 回归测试：2026-07-22 深度评估发现的三个 bug。

Bug 1: FactorEval.ic_summary 返回键与 core.ic_core.ic_summary 不一致
       → 修：facade 同时返回两套键名（facade 风格 + core 兼容键）
Bug 2: evaluation/pipeline/engine.py 的 _evaluate_single 不做列大小写归一化
       → 导致 eval run --factor X 对 FactorCache 因子报 "common: 116 dates, 0 stocks"
       → 修：在 _evaluate_single 入口处把 factor_panel 和 close_panel 的列名统一为大写
       → 还修：cli_commands/factor/_eval_cmds.py 中 _load_panels 在 DataLoader 找不到因子时
         回退查 FactorCache（覆盖 consolidated_v3 等已注册但未在 FactorDiscovery 目录下的因子）
Bug 3: FactorEval.ir 用 window//2 做 min_periods，window=60 时需 30 天，116 天数据全 nan
       → 修：window>=20 时 min_periods = max(2, window//4)，否则 window//2
附件 Bug 4: _cmd_eval 的 sentinel.touch() 失败当 --output 父目录不存在
       → 修：先 mkdir -p 再 touch
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ══════════════════════════════════════════════════════════════════════════
# Bug 1: ic_summary 返回兼容键
# ══════════════════════════════════════════════════════════════════════════


def test_bug1_ic_summary_returns_both_key_styles():
    """FactorEval.ic_summary 应同时返回 facade 风格键和 core 兼容键."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    # 构造一个稳定正 IC 的序列
    rng = np.random.default_rng(42)
    ic_series = pd.Series(rng.normal(0.05, 0.02, 60), name="ic")

    summary = FactorEval.ic_summary(ic_series)

    # Facade 风格键（已有调用方依赖）
    assert "mean_ic" in summary, "missing facade key 'mean_ic'"
    assert "std_ic" in summary, "missing facade key 'std_ic'"
    assert "ir" in summary, "missing facade key 'ir'"
    assert "t_stat" in summary, "missing facade key 't_stat'"
    assert "p_value" in summary, "missing facade key 'p_value'"
    assert "pos_pct" in summary, "missing facade key 'pos_pct'"
    assert "n_days" in summary, "missing facade key 'n_days'"

    # Core 兼容键（第三方脚本可能用这套）
    assert "ic_mean" in summary, "missing compat key 'ic_mean'"
    assert "ic_std" in summary, "missing compat key 'ic_std'"
    assert "ic_ir" in summary, "missing compat key 'ic_ir'"
    assert "ic_positive_ratio" in summary, "missing compat key 'ic_positive_ratio'"
    assert "ic_significance" in summary, "missing compat key 'ic_significance'"

    # 两套键值应一致
    assert summary["mean_ic"] == summary["ic_mean"]
    assert summary["std_ic"] == summary["ic_std"]
    assert summary["ir"] == summary["ic_ir"]
    assert summary["pos_pct"] == summary["ic_positive_ratio"]
    assert summary["p_value"] == summary["ic_significance"]


def test_bug1_ic_summary_short_series_returns_all_nan_keys():
    """短序列（< 5 天）应返回两套键全 nan."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    ic_short = pd.Series([0.01, 0.02], name="ic")
    summary = FactorEval.ic_summary(ic_short)

    expected_keys = {
        "mean_ic",
        "std_ic",
        "ir",
        "t_stat",
        "p_value",
        "pos_pct",
        "n_days",
        "ic_mean",
        "ic_std",
        "ic_ir",
        "ic_positive_ratio",
        "ic_significance",
    }
    assert expected_keys.issubset(summary.keys()), (
        f"missing: {expected_keys - set(summary.keys())}"
    )
    assert summary["n_days"] == 0
    assert np.isnan(summary["mean_ic"])
    assert np.isnan(summary["ic_mean"])


# ══════════════════════════════════════════════════════════════════════════
# Bug 2: engine.py 列大小写归一化
# ══════════════════════════════════════════════════════════════════════════


def _make_panel(
    n_dates: int, n_stocks: int, prefix: str = "000", seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-05", periods=n_dates, freq="B")
    cols = [f"{prefix}{i:04d}.SZ" for i in range(n_stocks)]
    return pd.DataFrame(
        rng.normal(0, 1, (n_dates, n_stocks)), index=dates, columns=cols
    )


def test_bug2_evaluate_single_normalizes_column_case():
    """_evaluate_single 应在 case 不匹配时仍正确对齐."""
    from analysis_v2.evaluation.pipeline.engine import _evaluate_single
    from analysis_v2.evaluation.pipeline.config import EvaluationConfig

    # factor panel 用小写列名
    factor_panel = _make_panel(20, 50).copy()
    factor_panel.columns = [c.lower() for c in factor_panel.columns]

    # close panel 用大写列名
    close_panel = _make_panel(25, 55, seed=1)

    config = EvaluationConfig()
    # 必要的最小配置（避免触发 quality_gate 过严）
    config.quality_gate.ic.min_periods = 5
    config.quality_gate.ic.min_stocks = 30

    result = _evaluate_single(
        factor_panel=factor_panel,
        close_panel=close_panel,
        factor_name="test_factor",
        config=config,
    )

    # 主要断言：不返回 None（即没因 0 stocks 被拒）
    assert result is not None, (
        "Bug 2 regress: factor/columns case mismatch caused 0-stock rejection"
    )
    assert "ic_mean" in result or "factor_name" in result


def test_bug2_evaluate_single_zero_overlap_still_rejected():
    """完全不重叠的列名仍应被拒（防止归一化掩盖真错）."""
    from analysis_v2.evaluation.pipeline.engine import _evaluate_single
    from analysis_v2.evaluation.pipeline.config import EvaluationConfig

    factor_panel = _make_panel(20, 30, prefix="600").copy()  # 6xxxxx
    close_panel = _make_panel(20, 30, prefix="300").copy()  # 3xxxxx，统一大写后仍不交集

    config = EvaluationConfig()
    config.quality_gate.ic.min_periods = 5
    config.quality_gate.ic.min_stocks = 30

    result = _evaluate_single(
        factor_panel=factor_panel,
        close_panel=close_panel,
        factor_name="test_factor",
        config=config,
    )
    assert result is None, "completely disjoint symbols should still be rejected"


# ══════════════════════════════════════════════════════════════════════════
# Bug 3: FactorEval.ir min_periods 自适应
# ══════════════════════════════════════════════════════════════════════════


def test_bug3_ir_short_window_has_values():
    """116 天数据上 window=60 不再全 nan."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    rng = np.random.default_rng(0)
    ic = pd.Series(rng.normal(0.05, 0.02, 116), name="ic")

    ir = FactorEval.ir(ic, window=60)
    # 之前 min_periods=30 会导致前 59 天全 nan，60+ 天才有数据；116 天数据应当 ~57 个有效
    n_valid = ir.notna().sum()
    assert n_valid > 0, "Bug 3 regress: 116 days with window=60 still all-nan"
    # 自适应 min_periods = max(2, 60//4) = 15，所以前 14 天 nan，第 15 天起有值
    assert n_valid >= 100, f"expected >=100 valid values, got {n_valid}"


def test_bug3_ir_window_too_small_raises():
    """window < 2 应该 raise."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    with pytest.raises(ValueError, match="window must be >= 2"):
        FactorEval.ir(pd.Series([0.1, 0.2]), window=1)


def test_bug3_ir_window_2_works():
    """window=2 边界情况应工作."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    ic = pd.Series(np.random.default_rng(0).normal(0, 1, 10))
    ir = FactorEval.ir(ic, window=2)
    assert ir.notna().any()


# ══════════════════════════════════════════════════════════════════════════
# Bug 4: _cmd_eval sentinel 父目录创建
# ══════════════════════════════════════════════════════════════════════════


def test_bug4_eval_run_creates_missing_output_dir(tmp_path, monkeypatch):
    """_cmd_eval --output <nonexistent_dir> 不应 KeyError，应 mkdir -p.

    通过 background=True + patch submit_callable 让函数走完 sentinel 创建后就退出。
    """
    import argparse

    nonexistent = tmp_path / "deep_x" / "nested" / "factor"
    args = argparse.Namespace(
        output=str(nonexistent),
        background=True,  # 走 background 分支，sentinel touch 后立刻调 submit_callable
        date="2026-01-05",
        start="2026-01-05",
        end="2026-06-30",
        full=False,
        stability=False,
        compare=False,
        correlation=False,
        skip_returns=False,
        factors=None,
        expr=None,
        expr_file=None,
        periods=None,
        tolerance=None,
        factor_dir=None,
        workers=1,
        chunk_days=None,
        quick=True,
    )

    # 让 has_run_context 返回 False（避免 args.output 被覆盖）
    import analysis_v2.cli_commands.factor._eval_cmds as mod

    monkeypatch.setattr(mod, "has_run_context", lambda: False)

    # 让 submit_callable 直接返回 0，避免实际跑后台 pipeline
    import sys
    import types

    fake_pipeline_module = types.ModuleType("analysis_v2.cli_commands.pipeline")
    fake_pipeline_module.submit_callable = lambda *_args, **_kw: 0  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "analysis_v2.cli_commands.pipeline", fake_pipeline_module
    )

    # 触发 _cmd_eval（应能完整跑到 return 0）
    rc = mod._cmd_eval(args)

    # 主要断言：父目录被创建（之前会 KeyError）
    assert nonexistent.exists(), "Bug 4: parent dir was not created"
    assert (nonexistent / ".started").exists(), (
        "sentinel.touch() should have succeeded after mkdir -p"
    )
    assert rc == 0 or rc is None  # background=True 时返回 submit_callable 的返回值
