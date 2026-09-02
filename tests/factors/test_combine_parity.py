"""因子合成的黄金快照 —— S1 收敛前后必须逐值不变。

背景（`docs/plans/single_strategy_execution_plan_20260901.md` §S1）：仓库里
"把 N 个因子揉成一个分数"这件事有 **6 份**独立实现。S1 把算法体收敛到
`factors/combine/`，其余五处改成薄壳转发。这次收敛的全部价值就是
"数学一份、数值不变"，所以先在这里冻结迁移前的具体数值。

用法纪律（照抄 `tests/backtesting/test_engine_parity.py` 的做法）：

1. 迁移**前**先跑一次，快照单独提交（该提交不含任何逻辑改动）；
2. 迁移后同一批快照必须全绿；
3. **任何一个对不上就停下来查，不要顺手接受新值**。若确认是"本来就在漂"
   （#1 strategies 侧与 #4 ml fusion 侧是已知的 fork，见
   `_fusion_adapter.py` 的 docstring），必须在提交信息里逐值记录
   before/after 与原因。

快照存的是每个入口输出面板的四个标量摘要（sum / 首行 sum / 末行 sum /
非空格子数）。面板逐值相同 ⟺ 这四个数相同，在 1e-9 相对误差下足够灵敏，
又不至于把几万个浮点数写进仓库。
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RTOL = 1e-9
ATOL = 1e-12
_SNAPSHOT = Path(__file__).with_name("combine_parity_snapshot.json")

N_DATES = 120
N_SYMBOLS = 40
FACTOR_NAMES = ("f_alpha", "f_beta", "f_gamma")


# ═══════════════════════════════════════════════════════════════════════════
# 固定种子的合成面板
# ═══════════════════════════════════════════════════════════════════════════


def _panels() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20260901)
    idx = pd.bdate_range("2024-01-02", periods=N_DATES)
    cols = [f"S{i:04d}.SZ" for i in range(N_SYMBOLS)]

    log_ret = rng.normal(0.0004, 0.017, (N_DATES, N_SYMBOLS))
    close = pd.DataFrame(
        np.exp(np.cumsum(log_ret, axis=0)) * 12.0, index=idx, columns=cols
    )
    returns = close.pct_change(fill_method=None).shift(-1)

    factors: dict[str, pd.DataFrame] = {}
    for k, name in enumerate(FACTOR_NAMES):
        # 让因子与未来收益有一点真实相关，否则 IC 类算子退化成噪声
        signal = returns.shift(1).fillna(0.0) * (1.0 + k)
        noise = pd.DataFrame(
            rng.normal(0.0, 1.0, (N_DATES, N_SYMBOLS)), index=idx, columns=cols
        )
        factors[name] = signal * 8.0 + noise
    return factors, close, returns


_EMPTY_DIGEST = {
    "sum": 0.0,
    "sum_sq": 0.0,
    "weighted": 0.0,
    "first_row": 0.0,
    "last_row": 0.0,
    "n_valid": 0.0,
}


def _digest(panel: pd.DataFrame | None) -> dict[str, float]:
    """面板 → 六个标量摘要。

    ``sum`` 对 z-score / rank 类输出天然接近 0（每行去均值），单靠它认不出
    "整块符号翻转"这类改动，所以再取平方和与一个位置加权和：后者用
    ``(i+1)*(j+1)`` 做权重，任何一个格子挪位或变值都会体现在这个数上。
    """
    if panel is None or panel.empty:
        return dict(_EMPTY_DIGEST)
    values = panel.to_numpy(dtype=float)
    filled = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    rows = np.arange(1, filled.shape[0] + 1, dtype=float)[:, None]
    cols = np.arange(1, filled.shape[1] + 1, dtype=float)[None, :]
    return {
        "sum": float(np.nansum(values)),
        "sum_sq": float(np.nansum(values * values)),
        "weighted": float((filled * rows * cols).sum()),
        "first_row": float(np.nansum(values[0])),
        "last_row": float(np.nansum(values[-1])),
        "n_valid": float(np.isfinite(values).sum()),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 六个入口
# ═══════════════════════════════════════════════════════════════════════════

# #1 strategies/_runtime/weight/compose.py 的 10 个注册算子
_COMPOSE_OPS = (
    "equal",
    "ic_weighted",
    "ir_weighted",
    "rolling_ic",
    "risk_parity",
    "inverse_vol",
    "corr_penalized",
    "return_drawdown_ratio",
)


def _entry_strategies_compose(op_name: str) -> dict[str, float]:
    from analysis_v2.strategies._runtime.weight.compose import resolve_compose_op
    from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec

    factors, close, returns = _panels()
    meta = StrategyMeta(
        name=f"parity_{op_name}",
        directional_weights=dict.fromkeys(FACTOR_NAMES, 1.0),
        weight_compose=WeightComposeSpec(op=op_name, window=30, min_periods=10),
        top_k=10,
    )
    op = resolve_compose_op(op_name)
    # return_drawdown_ratio 默认要求逐信号净值曲线；显式走 T9 §7 的 IC 近似
    # 降级路径，这样它也能进 parity 保护（算法体不变，只是选了个已有分支）。
    extra = {"use_ic_proxy": True} if op_name == "return_drawdown_ratio" else {}
    return _digest(op(factors, returns, close, meta, **extra))


# #2 backtesting/strategy_compose.py::compose_factors
_COMPOSE_FACTORS_METHODS = (
    "equal_weight",
    "rank_composite",
    "ic_weighted",
    "pc1_anchor",
    "pca_ridge",
)


def _entry_compose_factors(method: str) -> dict[str, float]:
    from analysis_v2.backtesting.strategy_compose import Strategy, compose_factors

    factors, _close, returns = _panels()
    strategy = Strategy(
        name=f"parity_{method}",
        factors=list(FACTOR_NAMES),
        composite_method=method,  # type: ignore[arg-type]
    )
    return _digest(compose_factors(strategy, factors, returns_panel=returns))


# #5 factors/cross_section_ops.py::build_composite
def _entry_cross_section_ops() -> dict[str, float]:
    from analysis_v2.factors.cross_section_ops import build_composite

    factors, close, _returns = _panels()
    weights = dict.fromkeys(FACTOR_NAMES, 1.0)
    return _digest(build_composite(factors, weights, close=close))


# #6 evaluation/statistics/composite/builder.py::build_composite
def _entry_evaluation_builder() -> dict[str, float]:
    from analysis_v2.evaluation.statistics.composite.builder import (
        build_composite as eval_build_composite,
    )
    from analysis_v2.factors.cross_section_ops import cross_zscore

    factors, _close, _returns = _panels()
    zscore_panels = {name: cross_zscore(p) for name, p in factors.items()}
    weights = {name: {"equal": 1.0} for name in FACTOR_NAMES}
    return _digest(
        eval_build_composite(list(FACTOR_NAMES), "equal", zscore_panels, weights)
    )


# #3 backtesting/multi_factor.py 的 weight_scheme 分支
# 它把合成结果直接喂给 single_factor_backtest（需要 vectorbt，默认没装），
# 所以这里 monkeypatch 掉执行部分，只截取合成出来的 composite 面板。
_MULTI_FACTOR_SCHEMES = ("equal", "ic_ir")


def _entry_multi_factor(scheme: str) -> dict[str, float]:
    import analysis_v2.backtesting.multi_factor as mf

    factors, close, _returns = _panels()
    ohlcv = close.copy()

    captured: dict[str, pd.DataFrame] = {}

    def _capture(*, factor, **_kwargs):
        captured["composite"] = factor
        from analysis_v2.core.types import BacktestResult

        return BacktestResult(
            total_return=0.0,
            annual_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            equity_curve=[],
        )

    original = mf.single_factor_backtest
    mf.single_factor_backtest = _capture  # type: ignore[assignment]
    try:
        mf.multi_factor_backtest(
            ohlcv=ohlcv,
            factors=factors,
            factor_names=list(FACTOR_NAMES),
            weight_scheme=scheme,
        )
    finally:
        mf.single_factor_backtest = original  # type: ignore[assignment]
    return _digest(captured.get("composite"))


# #4 ml/platform/components/fusion 的三个 combiner（因果 expanding IC 口径，
# 与 #1 的全样本 IC 不是同一个算法——见 S1 §3.4 的说明）
_FUSION_COMBINERS = ("ic_weighted", "ir_weighted", "rolling_ic")


def _entry_ml_fusion(kind: str) -> dict[str, float]:
    from analysis_v2.ml.platform import Context
    from analysis_v2.ml.platform.components.fusion.weighted_combiners import (
        ICWeightedCombiner,
        IRWeightedCombiner,
        RollingICWeightedCombiner,
    )

    factors, _close, returns = _panels()
    long_panel = pd.concat(
        # .stack() 构造 (date, symbol) MultiIndex 长表；melt 做不到同等语义
        # （与 pyproject.toml 里 risk_model/exposures.py 的 PD013 豁免同理）
        {name: panel.stack() for name, panel in factors.items()},  # noqa: PD013
        axis=1,
    )
    long_panel.index = long_panel.index.set_names(["date", "symbol"])

    ctx = Context().with_panel("factor_panel", long_panel)
    ctx = ctx.with_panel("returns_panel", returns)

    combiner = {
        "ic_weighted": ICWeightedCombiner,
        "ir_weighted": IRWeightedCombiner,
        "rolling_ic": RollingICWeightedCombiner,
    }[kind]()
    return _digest(combiner(ctx))


@functools.lru_cache(maxsize=1)
def _collect() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for op in _COMPOSE_OPS:
        out[f"strategies_compose::{op}"] = _entry_strategies_compose(op)
    for method in _COMPOSE_FACTORS_METHODS:
        out[f"compose_factors::{method}"] = _entry_compose_factors(method)
    for scheme in _MULTI_FACTOR_SCHEMES:
        out[f"multi_factor::{scheme}"] = _entry_multi_factor(scheme)
    for kind in _FUSION_COMBINERS:
        out[f"ml_fusion::{kind}"] = _entry_ml_fusion(kind)
    out["cross_section_ops::build_composite"] = _entry_cross_section_ops()
    out["evaluation_builder::build_composite"] = _entry_evaluation_builder()
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 断言
# ═══════════════════════════════════════════════════════════════════════════


def _load_snapshot() -> dict[str, dict[str, float]]:
    if not _SNAPSHOT.exists():  # pragma: no cover - 首次生成
        pytest.skip(
            f"快照不存在：先运行 `python {Path(__file__).name}` 生成 "
            f"{_SNAPSHOT.name}，并单独提交该文件"
        )
    return json.loads(_SNAPSHOT.read_text(encoding="utf-8"))


@pytest.mark.parametrize("key", sorted(_collect().keys()))
def test_combine_entry_matches_snapshot(key: str) -> None:
    snapshot = _load_snapshot()
    assert key in snapshot, (
        f"快照里没有入口 {key!r}——新增入口必须显式加进快照，不能悄悄绕过 parity 保护"
    )
    current = _collect()[key]
    for field, expected in snapshot[key].items():
        got = current[field]
        assert got == pytest.approx(expected, rel=RTOL, abs=ATOL), (
            f"{key}.{field} 变了：{expected!r} → {got!r}。\n"
            f"S1 收敛不改数学——对不上就停下来查，不要顺手接受新值。"
        )


def test_snapshot_covers_every_entry() -> None:
    """快照必须覆盖当前所有入口——防止删掉入口后 parity 保护静默失效。"""
    snapshot = _load_snapshot()
    assert set(snapshot) == set(_collect()), (
        f"快照与当前入口集合不一致：\n"
        f"  只在快照里: {sorted(set(snapshot) - set(_collect()))}\n"
        f"  只在代码里: {sorted(set(_collect()) - set(snapshot))}"
    )


if __name__ == "__main__":  # pragma: no cover - 生成快照用
    _SNAPSHOT.write_text(
        json.dumps(_collect(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {_SNAPSHOT}")
