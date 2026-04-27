"""
Standalone test runner for edge case risk boundary tests.
Runs without pytest — manually executes test functions and captures results.
"""
import sys
import numpy as np
import pandas as pd
import traceback

# Mock missing optional dependencies (same as conftest.py)
class _FakeModule:
    def __getattr__(self, name):
        if name == "njit":
            return lambda x=None: (lambda f: f if x is None else x)
        return _FakeModule()
    def __call__(self, *args, **kwargs):
        return _FakeModule()

for _mod in ["akshare", "duckdb", "numba", "scipy", "sklearn", "tushare", "baostock"]:
    if _mod not in sys.modules:
        sys.modules[_mod] = _FakeModule()
        sys.modules[f"{_mod}.stats"] = _FakeModule()
        sys.modules[f"{_mod}.linear_model"] = _FakeModule()
        sys.modules[f"{_mod}.ta"] = _FakeModule()

sys.path.insert(0, "/sessions/focused-exciting-gauss/mnt/analysis_v2")

results = []
np.random.seed(42)

def run_test(name, test_fn):
    try:
        test_fn()
        results.append({"name": name, "status": "PASSED", "detail": ""})
        print(f"  ✓ {name}")
    except AssertionError as e:
        results.append({"name": name, "status": "FAILED", "detail": str(e)})
        print(f"  ✗ {name}: {e}")
    except Exception as e:
        results.append({"name": name, "status": "ERROR", "detail": f"{type(e).__name__}: {e}"})
        print(f"  ✗ {name}: {type(e).__name__}: {e}")


# ============================================================================
# Test 1: compute_recovery_time with integer index
# ============================================================================

def test_integer_index_crashes():
    """BUG: compute_recovery_time with integer index crashes on .days attribute."""
    from analysis_v2.risk.drawdown import compute_recovery_time
    prices = pd.Series([100.0, 101.0, 99.0, 98.0, 97.0, 96.0, 98.0, 102.0])
    try:
        compute_recovery_time(prices)
        raise AssertionError("Expected AttributeError on .days, but function did not crash")
    except AttributeError as e:
        if "days" in str(e):
            pass  # Expected — bug confirmed
        else:
            raise
    except Exception as e:
        raise AssertionError(f"Expected AttributeError on .days, got {type(e).__name__}: {e}")


def test_string_index_crashes():
    """BUG: compute_recovery_time with string index crashes."""
    from analysis_v2.risk.drawdown import compute_recovery_time
    prices = pd.Series(
        [100.0, 101.0, 99.0, 98.0],
        index=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
    )
    try:
        compute_recovery_time(prices)
        raise AssertionError("Expected crash on string index, but function did not crash")
    except (AttributeError, TypeError):
        pass  # Bug confirmed


def test_datetime_index_succeeds():
    """Baseline: with DatetimeIndex, compute_recovery_time should work."""
    from analysis_v2.risk.drawdown import compute_recovery_time
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    prices = pd.Series([100.0] * 30, index=dates, name="close")
    prices.iloc[10:15] = [95.0, 94.0, 93.0, 94.0, 95.0]
    result = compute_recovery_time(prices)
    assert "max_recovery_days" in result
    assert "current_recovery_days" in result
    assert "in_drawdown" in result


# ============================================================================
# Test 2: kelly_criterion with pathological inputs
# ============================================================================

def test_nan_win_rate_silent_zero():
    """BUG: kelly_criterion with NaN win_rate silently returns 0.0 (via np.clip).

    np.nan <= 0 → False, np.nan >= 1 → False, so validation passes.
    Then (nan * 2.0 - 0.4) / 2.0 = nan, but np.clip(nan, 0, 1) → 0.0.
    The caller receives 0.0 thinking it's a valid "no position" recommendation,
    but it actually came from invalid input.
    """
    from analysis_v2.risk.position import kelly_criterion
    result = kelly_criterion(win_rate=np.nan, win_loss_ratio=2.0)
    # The function returns 0.0 silently — this is the bug
    assert result == 0.0, f"Expected 0.0 (silent NaN clipping), got {result}"


def test_nan_win_loss_ratio_silent_zero():
    """BUG: NaN win_loss_ratio also silently returns 0.0."""
    from analysis_v2.risk.position import kelly_criterion
    result = kelly_criterion(win_rate=0.6, win_loss_ratio=np.nan)
    # NaN comparison: 0.6 <= 0 → False, 0.6 >= 1 → False, passes validation
    # (0.6 * nan - 0.4) / nan = nan, np.clip(nan, 0, 1) → 0.0
    assert result == 0.0, f"Expected 0.0 (silent NaN clipping), got {result}"


def test_inf_win_rate_clipped():
    """kelly_criterion with inf win_rate: produces inf then clipped to 1.0, then fraction applied."""
    from analysis_v2.risk.position import kelly_criterion
    result = kelly_criterion(win_rate=np.inf, win_loss_ratio=2.0)
    # inf <= 0 → False, inf >= 1 → True → returns 0.0
    # Actually: inf >= 1 is True! So it returns 0.0 via the guard.
    assert result == 0.0, f"Expected 0.0 (inf >= 1 guard), got {result}"


def test_inf_win_loss_ratio_silent_zero():
    """BUG: inf win_loss_ratio → nan result → np.clip(nan, 0, 1) → 0.0 silently."""
    from analysis_v2.risk.position import kelly_criterion
    result = kelly_criterion(win_rate=0.6, win_loss_ratio=np.inf)
    # 0.6 * inf = inf, inf - 0.4 = inf, inf / inf = nan, np.clip(nan, 0, 1) → 0.0
    assert result == 0.0, f"Expected 0.0 (inf/inf → NaN → clipped to 0.0), got {result}"


def test_both_nan_silent_zero():
    """BUG: Both NaN inputs silently return 0.0."""
    from analysis_v2.risk.position import kelly_criterion
    result = kelly_criterion(win_rate=np.nan, win_loss_ratio=np.nan)
    assert result == 0.0, f"Expected 0.0 (double NaN clipped), got {result}"


# ============================================================================
# Test 3: risk_parity_position with pathological volatilities
# ============================================================================

def test_near_zero_vol_explosion():
    """BUG: Near-zero volatility causes weight explosion to ~100%."""
    from analysis_v2.risk.position import risk_parity_position
    vols = {"A": 1e-15, "B": 0.20, "C": 0.25}
    result = risk_parity_position(vols)
    # inv_vol_A = 1e15, inv_vol_B = 5, inv_vol_C = 4
    # weight_A = 1e15 / (1e15 + 9) ≈ 1.0
    assert result["A"] > 0.99, (
        f"Expected >0.99 (weight explosion), got {result['A']}"
    )


def test_extreme_scale_mix():
    """Extreme scale mix produces imbalanced weights."""
    from analysis_v2.risk.position import risk_parity_position
    vols = {"small_vol": 1e-10, "large_vol": 1e10}
    result = risk_parity_position(vols)
    assert result["small_vol"] > 0.999, f"Expected >0.999, got {result['small_vol']}"


def test_single_valid_vol():
    """Single valid vol gets 100% weight."""
    from analysis_v2.risk.position import risk_parity_position
    vols = {"valid": 0.20, "zero": 0.0, "negative": -0.10, "nan": float("nan")}
    result = risk_parity_position(vols)
    assert result["valid"] == 1.0, f"Expected 1.0, got {result['valid']}"
    assert result["zero"] == 0.0
    assert result["negative"] == 0.0
    assert result.get("nan", 0.0) == 0.0


def test_all_invalid_vols():
    """All invalid vols → all zero weights."""
    from analysis_v2.risk.position import risk_parity_position
    vols = {"A": 0.0, "B": -0.5, "C": float("nan")}
    result = risk_parity_position(vols)
    assert all(v == 0.0 for v in result.values()), f"Expected all zeros, got {result}"


def test_empty_vols():
    """Empty input → empty output."""
    from analysis_v2.risk.position import risk_parity_position
    result = risk_parity_position({})
    assert result == {}, f"Expected empty dict, got {result}"


# ============================================================================
# Run all tests
# ============================================================================

print("=" * 70)
print("Edge Case Risk Boundary Tests — 2026-04-27")
print("=" * 70)
print()

print("Test 1: compute_recovery_time integer/string index crashes")
run_test("test_integer_index_crashes", test_integer_index_crashes)
run_test("test_string_index_crashes", test_string_index_crashes)
run_test("test_datetime_index_succeeds", test_datetime_index_succeeds)
print()

print("Test 2: kelly_criterion pathological inputs")
run_test("test_nan_win_rate_silent_zero", test_nan_win_rate_silent_zero)
run_test("test_nan_win_loss_ratio_silent_zero", test_nan_win_loss_ratio_silent_zero)
run_test("test_inf_win_rate_clipped", test_inf_win_rate_clipped)
run_test("test_inf_win_loss_ratio_silent_zero", test_inf_win_loss_ratio_silent_zero)
run_test("test_both_nan_silent_zero", test_both_nan_silent_zero)
print()

print("Test 3: risk_parity_position pathological volatilities")
run_test("test_near_zero_vol_explosion", test_near_zero_vol_explosion)
run_test("test_extreme_scale_mix", test_extreme_scale_mix)
run_test("test_single_valid_vol", test_single_valid_vol)
run_test("test_all_invalid_vols", test_all_invalid_vols)
run_test("test_empty_vols", test_empty_vols)

print()
print("=" * 70)
passed = sum(1 for r in results if r["status"] == "PASSED")
failed = sum(1 for r in results if r["status"] == "FAILED")
errors = sum(1 for r in results if r["status"] == "ERROR")
total = len(results)
print(f"Results: {passed} passed, {failed} failed, {errors} errors, {total} total")
print("=" * 70)

if failed > 0 or errors > 0:
    print()
    print("Failed/Error details:")
    for r in results:
        if r["status"] in ("FAILED", "ERROR"):
            print(f"  {r['name']}: {r['detail']}")

# Save results
with open("/sessions/focused-exciting-gauss/mnt/analysis_v2/test_risk_boundary_results.txt", "w") as f:
    f.write(f"Date: 2026-04-27\n")
    f.write(f"Total: {total}, Passed: {passed}, Failed: {failed}, Errors: {errors}\n\n")
    for r in results:
        f.write(f"  [{r['status']}] {r['name']}\n")
        if r["detail"]:
            f.write(f"    {r['detail']}\n")
