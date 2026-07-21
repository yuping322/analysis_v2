"""Unit tests for event-driven decision rules (R01-R10).

Each rule is a SignalBase subclass that composes sub-signals and applies
threshold / direction logic. Tests isolate the rule logic by monkey-patching
sub-signal detect() methods and providing a MockDataSource for helper methods
(get_industry_classification, get_valuation, get_stock_daily, etc.).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.decision_rules import (
    ALL_RULE_SIGNAL_NAMES,
    RuleR01ConsensusPositiveSentiment,
    RuleR02NewsburstLlmDoubleConfirm,
    RuleR03PolicyPlusIndustry,
    RuleR04NewsIntensitySurge,
    RuleR05EarningsAnalystDoubleConfirm,
    RuleR06UnlockHighPB,
    RuleR07PledgeBlacklist,
    RuleR08LlmStrongNegative,
    RuleR09NewsDroughtWeak,
    RuleR10EventDensityAttack,
)

EXPECTED_COLS = ["date", "type", "direction", "strength", "metadata"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sig_df(
    signal_name: str,
    direction: str,
    strength: float,
    date: str = "2026-07-08",
    metadata: dict | None = None,
) -> pd.DataFrame:
    """Build a single-row DataFrame mimicking a sub-signal detect() return."""
    return pd.DataFrame(
        [
            {
                "date": date,
                "type": signal_name,
                "direction": direction,
                "strength": strength,
                "metadata": metadata or {},
            }
        ]
    )


class MockDataSource:
    """Mock data source for R03/R06/R09 helper methods."""

    _INDUSTRY_MAP: dict[str, str] = {
        "300059.SZ": "非银金融",
        "000001.SZ": "银行",
        "601318.SH": "非银金融",
    }

    def get_industry_classification(self, symbols, level="sw_l1"):
        rows = [
            {"symbol": s, "industry_name": self._INDUSTRY_MAP.get(s, "未知")}
            for s in symbols
        ]
        return pd.DataFrame(rows)

    def get_valuation(self, symbol, start_date=None, end_date=None):
        pb_map = {"000001.SZ": 6.2, "000002.SZ": 1.5}
        pb = pb_map.get(symbol, 1.0)
        return pd.DataFrame(
            {"pb_ratio": [pb]},
            index=pd.to_datetime([end_date or "2026-07-08"]),
        )

    def get_stock_daily(
        self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"
    ):
        n = count or 10
        dates = pd.bdate_range(end=end_date or "2026-07-08", periods=n)
        if symbol == "601318.SH":
            close = np.linspace(50, 46, n)
        else:
            close = np.linspace(50, 52, n)
        return pd.DataFrame(
            {
                "open": close * 0.99,
                "high": close * 1.01,
                "low": close * 0.98,
                "close": close,
                "volume": np.full(n, 5_000_000),
            },
            index=dates,
        )

    def current_market_state(self):
        return "attack"


def _patch_sector_aggregator(
    sentiment_map: dict[str, float] | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
):
    """Patch sector_aggregator.aggregate_industry_sentiment for R03."""
    from analysis_v2.data.news import sector_aggregator

    sentiments = sentiment_map or {"非银金融": 0.35, "银行": 0.12, "未知": 0.0}

    def _mock_aggregate(date, level="sw_l1", min_stock_coverage=1):
        rows = [{"industry": ind, "sentiment_mean": s} for ind, s in sentiments.items()]
        return pd.DataFrame(rows)

    if monkeypatch:
        monkeypatch.setattr(
            sector_aggregator, "aggregate_industry_sentiment", _mock_aggregate
        )
    else:
        sector_aggregator.aggregate_industry_sentiment = _mock_aggregate


# ---------------------------------------------------------------------------
# R01: Consensus + Flash Sentiment → OPEN_LONG
# ---------------------------------------------------------------------------


class TestR01ConsensusPositiveSentiment:
    def test_triggers_when_both_above_threshold(self):
        rule = RuleR01ConsensusPositiveSentiment(data_source=MockDataSource())
        rule._consensus.detect = lambda _s, _e=None: _sig_df(
            "news_consensus", "buy", 0.72, metadata={"n_sources": 5}
        )
        rule._sentiment.detect = lambda _s, _e=None: _sig_df(
            "news_flash_sentiment", "buy", 0.65, metadata={"sentiment_score": 0.65}
        )
        df = rule.detect("600519.SH", end_date="2026-07-08")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R01"
        assert row.metadata["action"] == "OPEN_LONG"
        assert row.direction == "buy"
        assert row.strength == pytest.approx(0.65)

    def test_no_trigger_consensus_below_threshold(self):
        rule = RuleR01ConsensusPositiveSentiment(data_source=None)
        rule._consensus.detect = lambda _s, _e=None: _sig_df(
            "news_consensus", "buy", 0.3
        )
        rule._sentiment.detect = lambda _s, _e=None: _sig_df(
            "news_flash_sentiment", "buy", 0.65
        )
        df = rule.detect("600519.SH")
        assert df.empty

    def test_no_trigger_sentiment_wrong_direction(self):
        rule = RuleR01ConsensusPositiveSentiment(data_source=None)
        rule._consensus.detect = lambda _s, _e=None: _sig_df(
            "news_consensus", "buy", 0.72
        )
        rule._sentiment.detect = lambda _s, _e=None: _sig_df(
            "news_flash_sentiment", "sell", 0.65
        )
        df = rule.detect("600519.SH")
        assert df.empty

    def test_empty_sub_signals(self):
        rule = RuleR01ConsensusPositiveSentiment(data_source=None)
        rule._consensus.detect = lambda _s, _e=None: pd.DataFrame(columns=EXPECTED_COLS)
        rule._sentiment.detect = lambda _s, _e=None: _sig_df(
            "news_flash_sentiment", "buy", 0.65
        )
        df = rule.detect("600519.SH")
        assert df.empty

    def test_schema(self):
        rule = RuleR01ConsensusPositiveSentiment(data_source=MockDataSource())
        rule._consensus.detect = lambda _s, _e=None: _sig_df("c", "buy", 0.72)
        rule._sentiment.detect = lambda _s, _e=None: _sig_df("s", "buy", 0.65)
        df = rule.detect("600519.SH")
        assert list(df.columns) == EXPECTED_COLS


# ---------------------------------------------------------------------------
# R02: News Burst + LLM Double Confirm → OPEN_LONG
# ---------------------------------------------------------------------------


class TestR02NewsburstLlmDoubleConfirm:
    def test_triggers_when_both_buy_and_above_threshold(self):
        rule = RuleR02NewsburstLlmDoubleConfirm(data_source=None)
        rule._burst.detect = lambda _s, _e=None: _sig_df(
            "stock_news_burst", "buy", 0.78, metadata={"burst_ratio": 3.5}
        )
        rule._llm.detect = lambda _s, _e=None: _sig_df(
            "llm_announcement_alert", "buy", 0.81, metadata={"llm_score": 0.81}
        )
        df = rule.detect("000858.SZ")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R02"
        assert row.metadata["action"] == "OPEN_LONG"
        assert row.strength == pytest.approx(0.78)

    def test_no_trigger_llm_sell_direction(self):
        rule = RuleR02NewsburstLlmDoubleConfirm(data_source=None)
        rule._burst.detect = lambda _s, _e=None: _sig_df(
            "stock_news_burst", "buy", 0.78
        )
        rule._llm.detect = lambda _s, _e=None: _sig_df(
            "llm_announcement_alert", "sell", 0.81
        )
        df = rule.detect("000858.SZ")
        assert df.empty

    def test_no_trigger_burst_below_threshold(self):
        rule = RuleR02NewsburstLlmDoubleConfirm(data_source=None)
        rule._burst.detect = lambda _s, _e=None: _sig_df("b", "buy", 0.3)
        rule._llm.detect = lambda _s, _e=None: _sig_df("l", "buy", 0.81)
        df = rule.detect("000858.SZ")
        assert df.empty


# ---------------------------------------------------------------------------
# R03: Policy Benefit + Industry Sentiment > 0 → OPEN_LONG
# ---------------------------------------------------------------------------


class TestR03PolicyPlusIndustry:
    def test_triggers_with_positive_industry_sentiment(self, monkeypatch):
        _patch_sector_aggregator(monkeypatch=monkeypatch)
        rule = RuleR03PolicyPlusIndustry(data_source=MockDataSource())
        rule._policy.detect = lambda _s, _e=None: _sig_df(
            "policy_benefit", "buy", 0.68, metadata={"policy_keywords": ["金融科技"]}
        )
        df = rule.detect("300059.SZ", end_date="2026-07-08")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R03"
        assert row.metadata["action"] == "OPEN_LONG"
        assert row.metadata["industry"] == "非银金融"
        assert row.metadata["industry_sentiment"] == pytest.approx(0.35)

    def test_no_trigger_policy_below_threshold(self, monkeypatch):
        _patch_sector_aggregator(monkeypatch=monkeypatch)
        rule = RuleR03PolicyPlusIndustry(data_source=MockDataSource())
        rule._policy.detect = lambda _s, _e=None: _sig_df("p", "buy", 0.3)
        df = rule.detect("300059.SZ")
        assert df.empty

    def test_no_trigger_negative_industry_sentiment(self, monkeypatch):
        _patch_sector_aggregator(
            {"非银金融": -0.2, "银行": -0.1}, monkeypatch=monkeypatch
        )
        rule = RuleR03PolicyPlusIndustry(data_source=MockDataSource())
        rule._policy.detect = lambda _s, _e=None: _sig_df("p", "buy", 0.68)
        df = rule.detect("300059.SZ")
        assert df.empty

    def test_triggers_when_industry_sentiment_missing(self, monkeypatch):
        """When industry sentiment is None (data unavailable), rule should still fire."""
        from analysis_v2.data.news import sector_aggregator

        monkeypatch.setattr(
            sector_aggregator,
            "aggregate_industry_sentiment",
            lambda *_a, **_k: pd.DataFrame(),
        )
        rule = RuleR03PolicyPlusIndustry(data_source=MockDataSource())
        rule._policy.detect = lambda _s, _e=None: _sig_df("p", "buy", 0.68)
        df = rule.detect("300059.SZ")
        assert not df.empty
        assert df.iloc[0].metadata["industry_sentiment"] is None


# ---------------------------------------------------------------------------
# R04: News Flash Rate + Market News Intensity → BOOST_WATCHLIST
# ---------------------------------------------------------------------------


class TestR04NewsIntensitySurge:
    def test_triggers_market_level(self):
        rule = RuleR04NewsIntensitySurge(data_source=None)
        rule._rate.detect = lambda _s, _e=None: _sig_df(
            "news_flash_rate",
            "buy",
            0.78,
            metadata={"total_flash": 187, "n_sources": 9},
        )
        rule._intensity.detect = lambda _s, _e=None: _sig_df(
            "market_news_intensity", "buy", 0.65, metadata={"total": 187}
        )
        df = rule.detect("__market__")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R04"
        assert row.metadata["action"] == "BOOST_WATCHLIST"
        assert row.metadata["scope"] == "market"

    def test_no_trigger_rate_below_threshold(self):
        rule = RuleR04NewsIntensitySurge(data_source=None)
        rule._rate.detect = lambda _s, _e=None: _sig_df("r", "buy", 0.3)
        rule._intensity.detect = lambda _s, _e=None: _sig_df("i", "buy", 0.65)
        df = rule.detect("__market__")
        assert df.empty

    def test_no_trigger_intensity_wrong_direction(self):
        rule = RuleR04NewsIntensitySurge(data_source=None)
        rule._rate.detect = lambda _s, _e=None: _sig_df("r", "buy", 0.78)
        rule._intensity.detect = lambda _s, _e=None: _sig_df("i", "sell", 0.65)
        df = rule.detect("__market__")
        assert df.empty


# ---------------------------------------------------------------------------
# R05: Earnings Surprise + Analyst Upgrade → OPEN_LONG
# ---------------------------------------------------------------------------


class TestR05EarningsAnalystDoubleConfirm:
    def test_triggers_when_both_buy_and_above_threshold(self):
        rule = RuleR05EarningsAnalystDoubleConfirm(data_source=None)
        rule._earnings.detect = lambda _s, _e=None: _sig_df(
            "performance_express_surprise", "buy", 0.75, metadata={"eps_surprise": 0.18}
        )
        rule._upgrade.detect = lambda _s, _e=None: _sig_df(
            "analyst_upgrade", "buy", 0.70, metadata={"new_rating": "买入"}
        )
        df = rule.detect("300750.SZ")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R05"
        assert row.metadata["action"] == "OPEN_LONG"
        assert row.strength == pytest.approx(0.70)

    def test_no_trigger_earnings_below_threshold(self):
        rule = RuleR05EarningsAnalystDoubleConfirm(data_source=None)
        rule._earnings.detect = lambda _s, _e=None: _sig_df("e", "buy", 0.4)
        rule._upgrade.detect = lambda _s, _e=None: _sig_df("u", "buy", 0.70)
        df = rule.detect("300750.SZ")
        assert df.empty

    def test_no_trigger_upgrade_not_buy(self):
        rule = RuleR05EarningsAnalystDoubleConfirm(data_source=None)
        rule._earnings.detect = lambda _s, _e=None: _sig_df("e", "buy", 0.75)
        rule._upgrade.detect = lambda _s, _e=None: _sig_df("u", "hold", 0.70)
        df = rule.detect("300750.SZ")
        assert df.empty


# ---------------------------------------------------------------------------
# R06: Unlock + PB > 5 → AVOID
# ---------------------------------------------------------------------------


class TestR06UnlockHighPB:
    def test_triggers_when_unlock_and_high_pb(self):
        rule = RuleR06UnlockHighPB(data_source=MockDataSource())
        rule._unlock.detect = lambda _s, _e=None: _sig_df(
            "restricted_unlock", "neutral", 0.55, metadata={"unlock_shares_pct": 0.12}
        )
        df = rule.detect("000001.SZ", end_date="2026-07-08")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R06"
        assert row.metadata["action"] == "AVOID"
        assert row.metadata["pb_ratio"] == pytest.approx(6.2)

    def test_no_trigger_pb_below_threshold(self):
        rule = RuleR06UnlockHighPB(data_source=MockDataSource())
        rule._unlock.detect = lambda _s, _e=None: _sig_df(
            "restricted_unlock", "neutral", 0.55
        )
        df = rule.detect("000002.SZ", end_date="2026-07-08")
        assert df.empty

    def test_no_trigger_unlock_below_threshold(self):
        rule = RuleR06UnlockHighPB(data_source=MockDataSource())
        rule._unlock.detect = lambda _s, _e=None: _sig_df(
            "restricted_unlock", "neutral", 0.2
        )
        df = rule.detect("000001.SZ", end_date="2026-07-08")
        assert df.empty

    def test_no_trigger_no_data_source(self):
        rule = RuleR06UnlockHighPB(data_source=None)
        rule._unlock.detect = lambda _s, _e=None: _sig_df(
            "restricted_unlock", "neutral", 0.55
        )
        df = rule.detect("000001.SZ")
        assert df.empty


# ---------------------------------------------------------------------------
# R07: Equity Pledge → BLACKLIST
# ---------------------------------------------------------------------------


class TestR07PledgeBlacklist:
    def test_triggers_when_pledge_above_threshold(self):
        rule = RuleR07PledgeBlacklist(data_source=None)
        rule._pledge.detect = lambda _s, _e=None: _sig_df(
            "equity_pledge", "sell", 0.62, metadata={"pledge_ratio": 0.78}
        )
        df = rule.detect("002415.SZ")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R07"
        assert row.metadata["action"] == "BLACKLIST"

    def test_no_trigger_below_threshold(self):
        rule = RuleR07PledgeBlacklist(data_source=None)
        rule._pledge.detect = lambda _s, _e=None: _sig_df("equity_pledge", "sell", 0.3)
        df = rule.detect("002415.SZ")
        assert df.empty

    def test_no_trigger_empty_pledge(self):
        rule = RuleR07PledgeBlacklist(data_source=None)
        rule._pledge.detect = lambda _s, _e=None: pd.DataFrame(columns=EXPECTED_COLS)
        df = rule.detect("002415.SZ")
        assert df.empty


# ---------------------------------------------------------------------------
# R08: LLM Strong Negative → OPEN_SHORT
# ---------------------------------------------------------------------------


class TestR08LlmStrongNegative:
    def test_triggers_when_llm_sell_and_above_threshold(self):
        rule = RuleR08LlmStrongNegative(data_source=None)
        rule._llm.detect = lambda _s, _e=None: _sig_df(
            "llm_announcement_alert", "sell", 0.83, metadata={"llm_score": -0.83}
        )
        df = rule.detect("600036.SH")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R08"
        assert row.metadata["action"] == "OPEN_SHORT"
        assert row.direction == "sell"

    def test_no_trigger_below_threshold(self):
        rule = RuleR08LlmStrongNegative(data_source=None)
        rule._llm.detect = lambda _s, _e=None: _sig_df(
            "llm_announcement_alert", "sell", 0.5
        )
        df = rule.detect("600036.SH")
        assert df.empty

    def test_no_trigger_buy_direction(self):
        rule = RuleR08LlmStrongNegative(data_source=None)
        rule._llm.detect = lambda _s, _e=None: _sig_df(
            "llm_announcement_alert", "buy", 0.83
        )
        df = rule.detect("600036.SH")
        assert df.empty


# ---------------------------------------------------------------------------
# R09: News Drought + Weak Return → REDUCE
# ---------------------------------------------------------------------------


class TestR09NewsDroughtWeak:
    def test_triggers_when_drought_and_negative_return(self):
        rule = RuleR09NewsDroughtWeak(data_source=MockDataSource())
        rule._drought.detect = lambda _s, _e=None: _sig_df(
            "news_drought", "neutral", 0.65, metadata={"drought_days": 8}
        )
        df = rule.detect("601318.SH", end_date="2026-07-08")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R09"
        assert row.metadata["action"] == "REDUCE"
        assert row.direction == "sell"

    def test_no_trigger_drought_below_threshold(self):
        rule = RuleR09NewsDroughtWeak(data_source=MockDataSource())
        rule._drought.detect = lambda _s, _e=None: _sig_df(
            "news_drought", "neutral", 0.3
        )
        df = rule.detect("601318.SH")
        assert df.empty

    def test_no_trigger_positive_return(self):
        """When 5d return >= threshold (-5%), should not trigger."""
        rule = RuleR09NewsDroughtWeak(data_source=MockDataSource())
        rule._drought.detect = lambda _s, _e=None: _sig_df(
            "news_drought", "neutral", 0.65
        )
        # 000001.SZ uses rising close → positive return
        df = rule.detect("000001.SZ", end_date="2026-07-08")
        assert df.empty

    def test_no_trigger_no_data_source(self):
        rule = RuleR09NewsDroughtWeak(data_source=None)
        rule._drought.detect = lambda _s, _e=None: _sig_df(
            "news_drought", "neutral", 0.65
        )
        df = rule.detect("601318.SH")
        assert df.empty


# ---------------------------------------------------------------------------
# R10: Event Density + Attack State → MARKET_ALERT
# ---------------------------------------------------------------------------


class TestR10EventDensityAttack:
    def test_triggers_when_density_above_threshold(self):
        rule = RuleR10EventDensityAttack(data_source=MockDataSource())
        rule._density.detect = lambda _s, _e=None: _sig_df(
            "market_event_density",
            "buy",
            0.82,
            metadata={"density_5d": 22, "pool": "csi500"},
        )
        df = rule.detect("__market__")
        assert not df.empty
        row = df.iloc[0]
        assert row.metadata["rule_id"] == "R10"
        assert row.metadata["action"] == "MARKET_ALERT"
        assert row.metadata["scope"] == "market"

    def test_no_trigger_density_below_threshold(self):
        rule = RuleR10EventDensityAttack(data_source=MockDataSource())
        rule._density.detect = lambda _s, _e=None: _sig_df("d", "buy", 0.3)
        df = rule.detect("__market__")
        assert df.empty

    def test_no_trigger_non_attack_state(self):
        class NonAttackDS(MockDataSource):
            def current_market_state(self):
                return "defend"

        rule = RuleR10EventDensityAttack(data_source=NonAttackDS())
        rule._density.detect = lambda _s, _e=None: _sig_df("d", "buy", 0.82)
        df = rule.detect("__market__")
        assert df.empty

    def test_triggers_when_state_none_degrades(self):
        class NoStateDS(MockDataSource):
            def current_market_state(self):
                _exc = RuntimeError("no data")
                raise _exc

        rule = RuleR10EventDensityAttack(data_source=NoStateDS())
        rule._density.detect = lambda _s, _e=None: _sig_df("d", "buy", 0.82)
        df = rule.detect("__market__")
        assert not df.empty


# ---------------------------------------------------------------------------
# Registry & metadata tests
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_all_10_rules_registered(self):
        registered = set(ALL_RULE_SIGNAL_NAMES)
        for cls in [
            RuleR01ConsensusPositiveSentiment,
            RuleR02NewsburstLlmDoubleConfirm,
            RuleR03PolicyPlusIndustry,
            RuleR04NewsIntensitySurge,
            RuleR05EarningsAnalystDoubleConfirm,
            RuleR06UnlockHighPB,
            RuleR07PledgeBlacklist,
            RuleR08LlmStrongNegative,
            RuleR09NewsDroughtWeak,
            RuleR10EventDensityAttack,
        ]:
            assert cls.name in registered

    def test_all_rules_have_decision_rule_type(self):
        for cls in [
            RuleR01ConsensusPositiveSentiment,
            RuleR02NewsburstLlmDoubleConfirm,
            RuleR03PolicyPlusIndustry,
            RuleR04NewsIntensitySurge,
            RuleR05EarningsAnalystDoubleConfirm,
            RuleR06UnlockHighPB,
            RuleR07PledgeBlacklist,
            RuleR08LlmStrongNegative,
            RuleR09NewsDroughtWeak,
            RuleR10EventDensityAttack,
        ]:
            assert cls.signal_type == "decision_rule"

    def test_all_rules_have_description(self):
        for cls in [
            RuleR01ConsensusPositiveSentiment,
            RuleR02NewsburstLlmDoubleConfirm,
            RuleR03PolicyPlusIndustry,
            RuleR04NewsIntensitySurge,
            RuleR05EarningsAnalystDoubleConfirm,
            RuleR06UnlockHighPB,
            RuleR07PledgeBlacklist,
            RuleR08LlmStrongNegative,
            RuleR09NewsDroughtWeak,
            RuleR10EventDensityAttack,
        ]:
            assert len(cls.description) > 0

    def test_rule_count(self):
        assert len(ALL_RULE_SIGNAL_NAMES) == 10
