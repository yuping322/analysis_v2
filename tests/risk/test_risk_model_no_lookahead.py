"""T6 判据 4——前视测试：Step 2 的横截面回归必须用 t-1 的暴露配 t 日收益。

构造一个在某天暴露发生"跳变"的合成数据集：跳变前后的暴露完全不同，且
跳变当天的收益是**只用跳变前（t-1）暴露**精确生成的（无噪声，方便做严格
数值判定）。

- 用正确的 t-1 滞后回归，应该精确还原生成收益时用的真实因子收益；
- 用（错误的）同日暴露回归，会得到明显不同的估计——这两者的差距证明了
  "用错暴露"和"用对暴露"在数值上是可分辨的，不是巧合对上的。

若 `estimate_factor_returns_panel` 内部改成用同日暴露（即删掉 `.shift(1)`），
本测试必须失败。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.risk_model.factor_returns import (
    _constrained_wls,
    estimate_factor_returns_panel,
)


def _make_break_dataset():
    rng = np.random.default_rng(7)
    symbols = [f"S{i:03d}" for i in range(40)]
    dates = pd.bdate_range("2024-01-02", periods=5)
    break_date = dates[2]  # 从这天起，"style" 暴露发生跳变
    pre_break_date = dates[1]  # 跳变前一天——回归"应该"用的暴露

    base = pd.Series(rng.normal(size=len(symbols)), index=symbols)
    jump = pd.Series(rng.normal(loc=5.0, scale=2.0, size=len(symbols)), index=symbols)

    style_rows = {}
    for d in dates:
        style_rows[d] = base if d < break_date else base + jump
    style_panel = pd.DataFrame(style_rows).T
    style_panel.index = dates
    style_panel.columns = symbols

    const_panel = pd.DataFrame(1.0, index=dates, columns=symbols)
    market_cap_panel = pd.DataFrame(1.0, index=dates, columns=symbols)

    exposure_panels = {"style": style_panel, "const": const_panel}

    # 跳变当天的收益只用 t-1（跳变前）暴露精确生成，无噪声。
    true_f_break = pd.Series({"style": 0.03, "const": 0.001})
    b_prev = pd.DataFrame(
        {
            "style": style_panel.loc[pre_break_date],
            "const": const_panel.loc[pre_break_date],
        }
    )
    r_break = b_prev.to_numpy() @ true_f_break.to_numpy()

    # 其余日期用极小噪声填充，只是为了让回归有"历史"可跑，不影响跳变日判定。
    returns_rows = {}
    for d in dates:
        if d == break_date:
            returns_rows[d] = pd.Series(r_break, index=symbols)
        else:
            returns_rows[d] = pd.Series(
                rng.normal(scale=1e-4, size=len(symbols)), index=symbols
            )
    returns_panel = pd.DataFrame(returns_rows).T
    returns_panel.index = dates
    returns_panel.columns = symbols

    return {
        "exposure_panels": exposure_panels,
        "market_cap_panel": market_cap_panel,
        "returns_panel": returns_panel,
        "break_date": break_date,
        "pre_break_date": pre_break_date,
        "true_f_break": true_f_break,
        "b_prev": b_prev,
        "symbols": symbols,
    }


def test_factor_returns_use_t_minus_1_exposure_not_same_day():
    data = _make_break_dataset()

    factor_returns, _residuals = estimate_factor_returns_panel(
        data["returns_panel"],
        data["exposure_panels"],
        data["market_cap_panel"],
        industry_factor_names=[],
        min_obs=10,
    )

    recovered = factor_returns.loc[data["break_date"]]
    true_f = data["true_f_break"]

    # 正确用 t-1 暴露：应该（近似）精确还原生成收益时的真实因子收益。
    assert abs(recovered["style"] - true_f["style"]) < 1e-6
    assert abs(recovered["const"] - true_f["const"]) < 1e-6

    # 反证：如果（错误地）用同日暴露回归，结果会明显偏离真实值——
    # 证明"用对/用错暴露"在这份数据上是可分辨的，不是巧合对上。
    style_same_day = data["exposure_panels"]["style"].loc[data["break_date"]]
    const_same_day = data["exposure_panels"]["const"].loc[data["break_date"]]
    x_wrong = pd.DataFrame(
        {"style": style_same_day, "const": const_same_day}
    ).to_numpy()
    y = data["returns_panel"].loc[data["break_date"]].to_numpy()
    w = np.ones(len(data["symbols"]))
    wrong_fit = _constrained_wls(x_wrong, y, w, None)

    assert abs(wrong_fit[0] - true_f["style"]) > 0.01, (
        "用同日暴露回归也精确还原了真实值——这份合成数据不足以分辨"
        "t-1 与同日暴露的差异，测试本身需要重新设计"
    )


def test_first_date_has_no_factor_return_no_t_minus_1_available():
    """首日没有 t-1 暴露，理应完全不出现在因子收益结果里（不是留 0/NaN 行）。"""
    data = _make_break_dataset()
    factor_returns, _residuals = estimate_factor_returns_panel(
        data["returns_panel"],
        data["exposure_panels"],
        data["market_cap_panel"],
        industry_factor_names=[],
        min_obs=10,
    )
    first_date = data["returns_panel"].index[0]
    assert first_date not in factor_returns.index
