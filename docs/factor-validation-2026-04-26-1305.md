# Factor Random Sampling Validation Report

**Execution Time:** 2026-04-26 13:05
**Random Seed:** 20260426
**Date Range:** 2025-01-01 ~ 2026-04-25
**Sampling Plan:** 3 trading days x 20 factors/day
**Test Symbol:** 000001

---

## 1. Sampling Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 60 |
| Passed | 51 (85.0%) |
| Warned | 2 (3.3%) |
| Failed | 7 (11.7%) |
| Pass Rate | 88.3% |

### 1.1 Trading Day Distribution

- **2025-03-25**: 20 factors, 3 failed
- **2025-04-29**: 20 factors, 2 failed
- **2025-09-05**: 20 factors, 2 failed

### 1.2 Category Pass Rates

| Category | Total | Pass | Warn | Fail | Pass Rate |
|----------|-------|------|------|------|-----------|
| alpha101 | 2 | 2 | 0 | 0 | 100.0% |
| alpha191 | 1 | 1 | 0 | 0 | 100.0% |
| analyst | 1 | 1 | 0 | 0 | 100.0% |
| barra | 2 | 2 | 0 | 0 | 100.0% |
| candlestick | 2 | 2 | 0 | 0 | 100.0% |
| custom | 2 | 1 | 1 | 0 | 100.0% |
| events | 2 | 2 | 0 | 0 | 100.0% |
| financial | 1 | 1 | 0 | 0 | 100.0% |
| growth | 2 | 2 | 0 | 0 | 100.0% |
| gs_quant | 3 | 0 | 0 | 3 | 0.0% |
| industry | 2 | 2 | 0 | 0 | 100.0% |
| intraday | 3 | 3 | 0 | 0 | 100.0% |
| macro | 2 | 2 | 0 | 0 | 100.0% |
| momentum | 3 | 2 | 1 | 0 | 100.0% |
| money_flow | 3 | 3 | 0 | 0 | 100.0% |
| multi_factor | 2 | 2 | 0 | 0 | 100.0% |
| northbound | 2 | 2 | 0 | 0 | 100.0% |
| price_position | 3 | 3 | 0 | 0 | 100.0% |
| qlib | 2 | 0 | 0 | 2 | 0.0% |
| quality | 3 | 3 | 0 | 0 | 100.0% |
| risk_factors | 2 | 2 | 0 | 0 | 100.0% |
| talib | 2 | 0 | 0 | 2 | 0.0% |
| technical | 3 | 3 | 0 | 0 | 100.0% |
| trend_efficiency | 3 | 3 | 0 | 0 | 100.0% |
| valuation | 2 | 2 | 0 | 0 | 100.0% |
| volatility | 3 | 3 | 0 | 0 | 100.0% |
| volume | 2 | 2 | 0 | 0 | 100.0% |

### 1.3 Error Type Distribution

| Error Type | Count | Description |
|------------|-------|-------------|
| time_alignment | 7 | Last date 2024-12-31 != expected 2025-03-25 |
| exception | 5 | __name__ |
| bad_type | 2 | Returned MagicMock instead of Series/DataFrame |
| high_nan_ratio | 1 | NaN ratio: 98.00% |
| empty_output | 1 | Empty Series returned |

### 1.4 Severity Distribution

| Level | Count | Meaning |
|-------|-------|---------|
| P0 | 5 | Crash - computation throws exception |
| P1 | 3 | Numerical error - wrong type, infinity, empty output |
| P2 | 8 | Boundary not handled - high NaN ratio, time misalignment |

---

## 2. Failed Factor Details

Total 9 problematic factors (including warnings):

### [FAIL] talib_NATR_21

- **Category:** talib
- **Date:** 2025-03-25
- **Status:** fail
- **Metrics:** {}

  - [P0] exception: __name__
    ```
    Traceback (most recent call last):
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/docs/factor_validation_runner.py", line 284, in validate_factor
        output = factor.compute(symbol, end_date=end_date, count=count)
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/analysis_v2/factors/factory.py", line 94, in compute
        if self._func.__name__.startswith('talib_'):
      File "/usr/lib/python3.10/unittest/mock.py", line 645, in __getattr__
        raise AttributeError(name)
    AttributeError: __
    ```

### [FAIL] <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='247950642691808'>HIGH10

- **Category:** qlib
- **Date:** 2025-03-25
- **Status:** fail
- **Metrics:** {"output_type": "MagicMock"}

  - [P1] bad_type: Returned MagicMock instead of Series/DataFrame

### [FAIL] gs_downside_deviation

- **Category:** gs_quant
- **Date:** 2025-03-25
- **Status:** fail
- **Metrics:** {}

  - [P0] exception: Length of values (0) does not match length of index (100)
    ```
    Traceback (most recent call last):
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/docs/factor_validation_runner.py", line 284, in validate_factor
        output = factor.compute(symbol, end_date=end_date, count=count)
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/analysis_v2/factors/factory.py", line 111, in compute
        return pd.Series(result, index=df.index, name=self._output_names[0])
      File "/usr/local/lib/python3.10/dist-packages/pandas/core/series.py", line 578, in __init__
      
    ```

### [FAIL] talib_CORREL_20

- **Category:** talib
- **Date:** 2025-04-29
- **Status:** fail
- **Metrics:** {}

  - [P0] exception: __name__
    ```
    Traceback (most recent call last):
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/docs/factor_validation_runner.py", line 284, in validate_factor
        output = factor.compute(symbol, end_date=end_date, count=count)
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/analysis_v2/factors/factory.py", line 94, in compute
        if self._func.__name__.startswith('talib_'):
      File "/usr/lib/python3.10/unittest/mock.py", line 645, in __getattr__
        raise AttributeError(name)
    AttributeError: __
    ```

### [FAIL] gs_kurtosis

- **Category:** gs_quant
- **Date:** 2025-04-29
- **Status:** fail
- **Metrics:** {}

  - [P0] exception: Length of values (0) does not match length of index (100)
    ```
    Traceback (most recent call last):
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/docs/factor_validation_runner.py", line 284, in validate_factor
        output = factor.compute(symbol, end_date=end_date, count=count)
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/analysis_v2/factors/factory.py", line 111, in compute
        return pd.Series(result, index=df.index, name=self._output_names[0])
      File "/usr/local/lib/python3.10/dist-packages/pandas/core/series.py", line 578, in __init__
      
    ```

### [WARN] score

- **Category:** custom
- **Date:** 2025-04-29
- **Status:** warn
- **Metrics:** {"output_type": "Series", "length": 100, "nan_ratio": 0.98, "has_inf": false, "min": -0.01883857585620699, "max": 0.6738184161095198, "date_range": ["2024-11-29 00:00:00", "2025-04-29 00:00:00"]}

  - [P2] high_nan_ratio: NaN ratio: 98.00%

### [WARN] factor_momentum

- **Category:** momentum
- **Date:** 2025-09-05
- **Status:** warn
- **Metrics:** {"output_type": "Series", "length": 0, "has_inf": false, "date_range": [null, null]}

  - [P1] empty_output: Empty Series returned

### [FAIL] <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='247950642691808'>QTLD10

- **Category:** qlib
- **Date:** 2025-09-05
- **Status:** fail
- **Metrics:** {"output_type": "MagicMock"}

  - [P1] bad_type: Returned MagicMock instead of Series/DataFrame

### [FAIL] gs_rolling_returns

- **Category:** gs_quant
- **Date:** 2025-09-05
- **Status:** fail
- **Metrics:** {}

  - [P0] exception: __name__
    ```
    Traceback (most recent call last):
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/docs/factor_validation_runner.py", line 284, in validate_factor
        output = factor.compute(symbol, end_date=end_date, count=count)
      File "/sessions/charming-kind-mendel/mnt/analysis_v2/analysis_v2/factors/factory.py", line 94, in compute
        if self._func.__name__.startswith('talib_'):
      File "/usr/lib/python3.10/unittest/mock.py", line 645, in __getattr__
        raise AttributeError(name)
    AttributeError: __
    ```

### Suspected Systematic Bugs

- **<MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='247950642691808'>HIGH10**: errors=1, types=bad_type
- **<MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='247950642691808'>QTLD10**: errors=1, types=bad_type
- **gs_downside_deviation**: errors=1, types=exception
- **gs_kurtosis**: errors=1, types=exception
- **gs_rolling_returns**: errors=1, types=exception
- **talib_CORREL_20**: errors=1, types=exception
- **talib_NATR_21**: errors=1, types=exception

---

## 3. Common Patterns

### bad_type [P1]

- **Affected factors:** 1
- **Affected categories:** qlib

### empty_output [P1]

- **Affected factors:** 1
- **Affected categories:** momentum

### exception [P0]

- **Affected factors:** 2
- **Affected categories:** gs_quant, talib

### high_nan_ratio [P2]

- **Affected factors:** 1
- **Affected categories:** custom

### time_alignment [P2]

- **Affected factors:** 4
- **Affected categories:** events, financial, growth, quality

---

## 4. Repair Priority Suggestions

| Priority | Issue | Count | Suggestion |
|----------|-------|-------|------------|
| P0 | Crash/Exception | 5 | Check data source compatibility, mock completeness for: gs_downside_deviation, gs_kurtosis, gs_rolling_returns, talib_CORREL_20, talib_NATR_21 |
| P1 | Numerical Error | 3 | Check division by zero, empty data handling, boundary conditions |
| P2 | Boundary Not Handled | 8 | Check warmup period settings, data length sufficiency |

---

## 5. Unloaded Modules

All modules loaded successfully.

*Report generated: 2026-04-26 13:05*