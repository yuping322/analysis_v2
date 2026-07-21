"""回归测试(P2)：llm_factors.py 的 compute() 默认不得现场调用 LLM。

修复前，5 个 LLM 因子在 compute() 内无条件实例化 LLMScorer 并逐行调用
score_detailed()——因子计算触发真实网络调用，带来费用、非确定性、不可
复现问题。修复后默认关闭（ANALYSIS_LLM_LIVE 未设置/非真值），compute()
应直接返回空 Series，且不得触碰数据源或 LLMScorer。
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.factors.llm_factors import (
    LLMAnnouncementImpactFactor,
    LLMForecastImpactFactor,
    LLMNewsSentimentFactor,
    LLMQAEvasionFactor,
    LLMQASentimentFactor,
    _live_llm_enabled,
)

ALL_FACTOR_CLASSES = [
    LLMQASentimentFactor,
    LLMQAEvasionFactor,
    LLMAnnouncementImpactFactor,
    LLMForecastImpactFactor,
    LLMNewsSentimentFactor,
]


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv("ANALYSIS_LLM_LIVE", raising=False)


def test_live_disabled_by_default():
    assert _live_llm_enabled() is False


@pytest.mark.parametrize("factor_cls", ALL_FACTOR_CLASSES)
def test_compute_returns_empty_without_touching_data_source(factor_cls):
    """默认关闭时，compute() 直接返回空 Series，且不得调用 _get_data_source。"""
    factor = factor_cls()
    with patch(
        "analysis_v2.factors.llm_factors._get_data_source"
    ) as mock_get_ds:
        result = factor.compute("000001.SZ", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert result.empty
        mock_get_ds.assert_not_called()


def test_live_enabled_via_env(monkeypatch):
    monkeypatch.setenv("ANALYSIS_LLM_LIVE", "1")
    assert _live_llm_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "", "no"])
def test_live_disabled_for_falsy_env_values(monkeypatch, value):
    monkeypatch.setenv("ANALYSIS_LLM_LIVE", value)
    assert _live_llm_enabled() is False


def test_live_enabled_reaches_data_source(monkeypatch):
    """开启后应正常走到数据源（不再被早退拦截）。"""
    monkeypatch.setenv("ANALYSIS_LLM_LIVE", "1")
    factor = LLMQASentimentFactor()
    with patch(
        "analysis_v2.factors.llm_factors._get_data_source"
    ) as mock_get_ds:
        mock_ds = MagicMock()
        mock_ds.get_interactive_qa.return_value = pd.DataFrame()
        mock_get_ds.return_value = mock_ds
        factor.compute("000001.SZ", end_date="2024-12-31")
        mock_get_ds.assert_called_once()
