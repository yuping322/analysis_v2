# 因子随机抽样验证报告

**执行时间:** 2026-04-26 11:10
**随机种子:** 42
**日期范围:** 2025-01-01 ~ 2026-04-25
**抽样方案:** 3 个交易日 x 20 个因子/日
**测试股票:** 000001.XSHE, 600000.XSHG, 000333.XSHE, 600519.XSHG, 300750.XSHE

---

## 1. 抽样统计

| 指标 | 值 |
|------|-----|
| 总抽样数 | 60 |
| 通过 | 54 (90.0%) |
| 警告 | 3 (5.0%) |
| 失败 | 3 (5.0%) |
| 通过率 | 95.0% |

### 1.1 交易日分布

- **2025-01-20**: 20 因子, 1 失败
- **2025-04-01**: 20 因子, 1 失败
- **2025-08-01**: 20 因子, 1 失败

### 1.2 类别通过率

| 类别 | 总数 | 通过 | 警告 | 失败 | 通过率 |
|------|------|------|------|------|--------|
| alpha101 | 3 | 3 | 0 | 0 | 100.0% |
| alpha191 | 3 | 3 | 0 | 0 | 100.0% |
| analyst | 3 | 1 | 2 | 0 | 100.0% |
| barra | 3 | 3 | 0 | 0 | 100.0% |
| candlestick | 3 | 3 | 0 | 0 | 100.0% |
| custom | 3 | 2 | 1 | 0 | 100.0% |
| events | 3 | 3 | 0 | 0 | 100.0% |
| financial | 3 | 3 | 0 | 0 | 100.0% |
| growth | 3 | 3 | 0 | 0 | 100.0% |
| gs_quant | 3 | 0 | 0 | 3 | 0.0% |
| industry | 3 | 3 | 0 | 0 | 100.0% |
| intraday | 3 | 3 | 0 | 0 | 100.0% |
| macro | 3 | 3 | 0 | 0 | 100.0% |
| momentum | 3 | 3 | 0 | 0 | 100.0% |
| money_flow | 3 | 3 | 0 | 0 | 100.0% |
| multi_factor | 3 | 3 | 0 | 0 | 100.0% |
| northbound | 3 | 3 | 0 | 0 | 100.0% |
| price_position | 3 | 3 | 0 | 0 | 100.0% |
| quality | 3 | 3 | 0 | 0 | 100.0% |
| return_derived | 3 | 3 | 0 | 0 | 100.0% |

### 1.3 错误类型分布

| 错误类型 | 数量 | 描述 |
|----------|------|------|
| exception | 3 | 计算过程抛出异常 |
| empty_output | 2 | 返回空结果 |
| high_nan_ratio | 1 | NaN 比例过高 (>90%) |

### 1.4 严重程度分布

| 级别 | 数量 | 含义 |
|------|------|------|
| P0 | 3 | 崩溃 - 计算抛出异常 |
| P1 | 2 | 数值错误 - 类型错误、无穷值、空输出 |
| P2 | 1 | 边界未处理 - NaN 比例过高 |

---

## 2. 失败因子详细列表

共 6 个问题因子（含警告）：

### [WARN] analyst_eps_growth

- **类别:** analyst
- **日期:** 2025-01-20
- **状态:** warn
- **指标:** {'output_type': 'Series', 'length': 0}

  - [P1] empty_output: Empty Series returned

### [WARN] score

- **类别:** custom
- **日期:** 2025-01-20
- **状态:** warn
- **指标:** {'output_type': 'Series', 'length': 100, 'nan_ratio': np.float64(0.98), 'has_inf': np.False_, 'min': -0.11745068240011733, 'max': 1.6047836834790206, 'date_range': ['2024-08-22', '2025-01-20']}

  - [P2] high_nan_ratio: NaN ratio: 98.00%

### [FAIL] gs_sortino_ratio

- **类别:** gs_quant
- **日期:** 2025-01-20
- **状态:** fail
- **指标:** {}

  - [P0] exception: Length of values (0) does not match length of index (100)
    ```
    Traceback (most recent call last):
  File "/sessions/zealous-adoring-brahmagupta/mnt/outputs/factor_validation_runner.py", line 208, in validate_factor
    output = factor.compute(symbol, end_date=end...
    ```

### [FAIL] gs_excess_kurtosis

- **类别:** gs_quant
- **日期:** 2025-04-01
- **状态:** fail
- **指标:** {}

  - [P0] exception: Length of values (0) does not match length of index (100)
    ```
    Traceback (most recent call last):
  File "/sessions/zealous-adoring-brahmagupta/mnt/outputs/factor_validation_runner.py", line 208, in validate_factor
    output = factor.compute(symbol, end_date=end...
    ```

### [WARN] analyst_eps_growth

- **类别:** analyst
- **日期:** 2025-08-01
- **状态:** warn
- **指标:** {'output_type': 'Series', 'length': 0}

  - [P1] empty_output: Empty Series returned

### [FAIL] gs_rolling_sharpe

- **类别:** gs_quant
- **日期:** 2025-08-01
- **状态:** fail
- **指标:** {}

  - [P0] exception: Length of values (0) does not match length of index (100)
    ```
    Traceback (most recent call last):
  File "/sessions/zealous-adoring-brahmagupta/mnt/outputs/factor_validation_runner.py", line 208, in validate_factor
    output = factor.compute(symbol, end_date=end...
    ```

---

### 疑似系统性 Bug

- **gs_sortino_ratio**: 错误数=1, 类型=exception
- **gs_excess_kurtosis**: 错误数=1, 类型=exception
- **gs_rolling_sharpe**: 错误数=1, 类型=exception

---

## 3. 共性问题

### 1. 高 NaN 比例问题 [P2]

- **影响因子数:** 1
- **涉及类别:** custom
- **详情:** 1 个因子 NaN 比例超过 90%, 涉及类别: custom

### 2. 计算异常 [P0]

- **影响因子数:** 3
- **涉及类别:** gs_quant
- **详情:** 3 个因子计算时抛出异常, 涉及类别: gs_quant

---

## 4. 修复建议优先级

| 优先级 | 问题 | 数量 | 建议 |
|--------|------|------|------|
| P0 | 计算崩溃/异常 | 3 | 检查数据源接口兼容性、依赖模块 mock 完整性 |
| P1 | 数值异常 | 2 | 检查除零、空数据、边界条件处理 |
| P2 | NaN 比例过高 | 1 | 检查 warmup 期设置、数据长度是否充足 |

### 具体建议

- **exception** (3次): 影响 3 个因子 (gs_excess_kurtosis, gs_rolling_sharpe, gs_sortino_ratio)
- **empty_output** (2次): 影响 1 个因子 (analyst_eps_growth)
- **high_nan_ratio** (1次): 影响 1 个因子 (score)

---

## 5. 未加载模块

以下模块在加载时出错，其包含的因子未被验证：

所有模块加载成功。

*报告生成时间: 2026-04-26 11:10:55*
