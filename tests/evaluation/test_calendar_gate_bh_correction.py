"""Regression test: CalendarGate must apply multiple-testing correction
across its 5 calendar-effect tests instead of flagging "significant" on
any single nominal t_stat > 1.96.

With 5 independent tests at a nominal 5% level, P(at least one false
positive) ~= 1-(0.95)^5 ~= 22.6% — a factor with no real calendar
dependence still has better than 1-in-5 odds of tripping the old
unconditional "any |t| > 1.96" criterion.
"""

from __future__ import annotations

from analysis_v2.evaluation.gates.calendar_gate import CalendarGate


def test_bh_correction_rejects_a_single_borderline_effect_among_five():
    # t=2.06 -> two-sided p ~= 0.0394 (nominally "significant" at 0.05),
    # the other four are clearly non-significant. Under BH across 5 tests,
    # the smallest p-value needs to beat (1/5)*0.05 = 0.01 to survive —
    # 0.0394 doesn't, so this must NOT be flagged as significant once
    # corrected.
    breakdown = {
        "month_end": {"t_stat": 2.06},
        "month_start": {"t_stat": 0.5},
        "payday": {"t_stat": 0.3},
        "earnings_season": {"t_stat": 0.1},
        "option_expiry": {"t_stat": 0.05},
    }

    CalendarGate._apply_bh_correction(breakdown)

    assert breakdown["month_end"]["p_value"] < 0.05, "sanity: raw p should be nominal"
    assert not any(v["significant_bh"] for v in breakdown.values()), (
        f"a single borderline effect among 5 tests survived BH correction: {breakdown}"
    )


def test_bh_correction_accepts_a_strongly_significant_effect():
    # t=5.0 -> p ~= 6e-7, far below any BH threshold with 5 tests.
    breakdown = {
        "month_end": {"t_stat": 5.0},
        "month_start": {"t_stat": 0.5},
        "payday": {"t_stat": 0.3},
        "earnings_season": {"t_stat": 0.1},
        "option_expiry": {"t_stat": 0.05},
    }

    CalendarGate._apply_bh_correction(breakdown)

    assert breakdown["month_end"]["significant_bh"] is True
    assert breakdown["month_end"]["p_value_bh"] < 0.05


def test_bh_correction_handles_single_event():
    breakdown = {"month_end": {"t_stat": 2.5}}
    CalendarGate._apply_bh_correction(breakdown)
    assert "significant_bh" in breakdown["month_end"]
    assert breakdown["month_end"]["p_value_bh"] == breakdown["month_end"]["p_value"]
