"""panel_to_sequence 的前视安全测试（T8 判据 3）——不依赖 torch。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.models.torch_backend.panel import panel_to_sequence

DATES = pd.date_range("2024-01-01", periods=10, freq="D")
SYMBOLS = ["AAA", "BBB", "CCC"]


def _day_index_panel(dates: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    """每个日期的值 = 该日期在 dates 中的位置（所有 symbol 相同）。

    这样"第 t 个样本的窗口是否含有未来信息"可以直接用数值比较验证，
    不需要额外的跳变构造。
    """
    n = len(dates)
    values = np.tile(np.arange(n, dtype=np.float64).reshape(-1, 1), (1, len(symbols)))
    return pd.DataFrame(values, index=dates, columns=symbols)


def test_basic_shape():
    panels = {"f1": _day_index_panel(DATES, SYMBOLS)}
    lookback = 3
    x, index = panel_to_sequence(panels, lookback)

    n_dates = len(DATES)
    n_symbols = len(SYMBOLS)
    expected_n = (n_dates - lookback + 1) * n_symbols
    assert x.shape == (expected_n, lookback, 1)
    assert len(index) == expected_n
    assert index.names == ["date", "symbol"]


def test_no_lookahead_every_sample_window_matches_day_index():
    """核心防前视断言：标签日为第 t 天的样本，窗口必须恰好是
    [t-lookback+1, t] 的日索引值，不多不少——尤其不能包含 t+1 及之后。
    """
    lookback = 4
    panels = {"f1": _day_index_panel(DATES, SYMBOLS)}
    x, index = panel_to_sequence(panels, lookback)

    for k, (date, _symbol) in enumerate(index):
        label_day_idx = DATES.get_loc(date)
        window = x[k, :, 0]
        expected = np.arange(
            label_day_idx - lookback + 1, label_day_idx + 1, dtype=np.float64
        )
        np.testing.assert_array_equal(window, expected)
        # 显式断言：窗口内不含任何 > 标签日索引的未来值
        assert window.max() == label_day_idx
        assert window.max() <= label_day_idx


def test_no_lookahead_jump_construction():
    """构造 t 日跳变数据：t 日起值从 0 跳变为 999。

    第 (t-1) 日标签的样本窗口覆盖 [t-1-lookback+1, t-1]，不应触及跳变值；
    第 t 日标签的样本窗口覆盖 [t-lookback+1, t]，应恰好在窗口末尾看到跳变值
    （这是"当天"信息，不是"未来"信息，属于合法输入）。
    """
    lookback = 3
    jump_day = 6  # index into DATES
    values = np.zeros((len(DATES), len(SYMBOLS)))
    values[jump_day:, :] = 999.0
    panel = pd.DataFrame(values, index=DATES, columns=SYMBOLS)
    x, index = panel_to_sequence({"f1": panel}, lookback)

    before_date = DATES[jump_day - 1]
    at_date = DATES[jump_day]

    before_mask = index.get_level_values("date") == before_date
    at_mask = index.get_level_values("date") == at_date

    assert before_mask.any()
    assert at_mask.any()

    before_windows = x[before_mask]
    at_windows = x[at_mask]

    # 跳变前一日的样本：整段窗口都必须停留在跳变前的值上
    assert np.all(before_windows == 0.0)
    # 跳变当日的样本：窗口末尾（当天）应看到跳变值，窗口其余部分仍是历史值
    assert np.all(at_windows[:, -1, 0] == 999.0)
    assert np.all(at_windows[:, :-1, 0] == 0.0)


def test_lookback_one_equals_current_day_value():
    panels = {"f1": _day_index_panel(DATES, SYMBOLS)}
    x, index = panel_to_sequence(panels, lookback=1)
    for k, (date, _symbol) in enumerate(index):
        label_day_idx = DATES.get_loc(date)
        assert x[k, 0, 0] == label_day_idx


def test_multiple_factors_stack_on_last_axis():
    panels = {
        "f1": _day_index_panel(DATES, SYMBOLS),
        "f2": _day_index_panel(DATES, SYMBOLS) * 10,
    }
    x, _index = panel_to_sequence(panels, lookback=2)
    assert x.shape[-1] == 2
    np.testing.assert_array_equal(x[..., 1], x[..., 0] * 10)


def test_symbol_intersection_across_panels():
    panel_a = _day_index_panel(DATES, ["AAA", "BBB", "CCC"])
    panel_b = _day_index_panel(DATES, ["BBB", "CCC", "DDD"])
    _x, index = panel_to_sequence({"f1": panel_a, "f2": panel_b}, lookback=2)
    assert set(index.get_level_values("symbol")) == {"BBB", "CCC"}


def test_date_intersection_across_panels():
    panel_a = _day_index_panel(DATES, SYMBOLS)
    panel_b = _day_index_panel(DATES[2:], SYMBOLS)
    _x, index = panel_to_sequence({"f1": panel_a, "f2": panel_b}, lookback=2)
    # 公共日期从 DATES[2] 开始，lookback=2 时第一个可用标签日是 DATES[3]
    # （窗口 [DATES[2], DATES[3]] 才凑够两天历史）。
    assert index.get_level_values("date").min() == DATES[3]


def test_rejects_lookback_below_one():
    panels = {"f1": _day_index_panel(DATES, SYMBOLS)}
    with pytest.raises(ValueError, match="lookback"):
        panel_to_sequence(panels, lookback=0)


def test_rejects_empty_factor_panels():
    with pytest.raises(ValueError, match="factor_panels"):
        panel_to_sequence({}, lookback=2)


def test_rejects_insufficient_dates():
    panels = {"f1": _day_index_panel(DATES, SYMBOLS)}
    with pytest.raises(ValueError, match="insufficient"):
        panel_to_sequence(panels, lookback=len(DATES) + 1)


def test_rejects_no_common_symbols():
    panel_a = _day_index_panel(DATES, ["AAA"])
    panel_b = _day_index_panel(DATES, ["BBB"])
    with pytest.raises(ValueError, match="symbol"):
        panel_to_sequence({"f1": panel_a, "f2": panel_b}, lookback=2)
