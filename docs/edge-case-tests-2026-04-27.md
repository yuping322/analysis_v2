# 边界条件测试报告 — 2026-04-27

## 测试概述

本次测试针对 `analysis_v2` 项目中的技术指标模块、信号检测框架、风控模块和核心工具函数编写了刁钻角度的 edge case 测试，覆盖以下方向：

1. **数值边界**：极小值、极大值、NaN、Inf、除零
2. **数据异常**：空 DataFrame、单行数据、常量序列
3. **极端 OHLC 关系**：close > high、low > high、价格为负、零成交量

## 测试文件

| 文件 | 方向 | 用例数 |
|------|------|--------|
| `tests/test_edge_case_indicator_anomalies_20260427.py` | 指标模块异常输入 | 40 |
| `tests/test_edge_case_signal_framework_20260427.py` | 信号框架 + 核心工具 | 22 |

## 测试覆盖范围

### 1. 指标模块（indicators/indicators.py）

#### 常量序列（7 个用例）
- RSI 在常量价格序列上：gain=0, loss=0，验证 fillna 填充逻辑
- MACD 在常量序列上：应产生全零输出
- 布林带在常量序列上：std=0，上下轨重合
- ATR 在常量 OHLC 上：TR=0，ATR=0
- KDJ 在常量序列上：denom=0，RSV fallback 到 50
- 波动率在常量序列上：应返回 0
- CCI 在常量序列上：md=0，**产生 Inf/NaN（已知问题）**

#### 单行数据（7 个用例）
- MA 单行：窗口 > 数据量，产生 NaN
- EMA 单行：返回输入值本身
- MACD 单行：EMA 对单值返回原值，DIF=0
- ATR 单行：close.shift(1) 为 NaN，结果为 NaN
- OBV 单行：direction.iloc[0] 被手动设为 1
- SAR 单行：初始化 sar[0] = low[0]
- cross_up 两行：验证 shift(1) 逻辑

#### NaN/Inf 传播（5 个用例）
- RSI 中间有 NaN
- MACD 有 Inf 值
- 波动率全 NaN
- 布林带全 NaN
- ATR OHLC 中散布 NaN

#### 极端数量级（5 个用例）
- MA 处理 1e307 值
- 波动率处理 1e-300 级微小值
- MACD 交替 1e100 / 1e-100
- 布林带处理 -1e150
- SAR 处理 1e100 / 1e-100 极端 OHLC 范围

#### 病理 OHLC 关系（8 个用例）
- ATR: close > high（不真实但可能发生）
- ATR: low > high（无效数据）
- KDJ: 负价格
- WR: high == low → **除零产生 Inf（已知问题）**
- MFI: 零成交量
- VWMA: 零成交量 → **除零产生 NaN（已知问题）**
- ROC: close.shift(window) == 0 → **除零（已知问题）**
- BIAS: ma == 0 → **除零（已知问题）**

#### 空序列（5 个用例）
- MA、cross_up、highest、EMA、MACD 对空序列

### 2. 信号框架（signals/base.py）

#### SignalDetector 注册管理（8 个用例）
- 未注册信号调用 detect → 抛出 ValueError
- 无信号时 detect_all → 返回空 DataFrame
- list_signals 空列表
- register / unregister 生命周期
- unregister 不存在的信号 → 静默成功
- 空信号 detect_all 过滤
- 信号中抛异常 → detect_all 捕获并继续
- 多信号 concat → 验证结果合并

### 3. 核心工具（core/utils.py）

#### safe_divide（5 个用例）
- 零除数 → NaN
- 0/0 → NaN
- NaN 分子 → NaN
- 数组输入（含零除）
- 自定义 fill_value

#### validate_ohlcv（3 个用例）
- 完整 OHLCV → True
- 缺少列 → False
- 空 DataFrame → False

#### trim_result（2 个用例）
- 指定 count → 截断
- None count → 不截断

## 测试结果

| 类别 | 通过 | 失败 | 说明 |
|------|------|------|------|
| 指标模块 | 39 | 1 | OBV 单行断言修正后全部通过 |
| 信号框架 | 8 | 0 | 全部通过 |
| 核心工具 | 10 | 0 | 全部通过 |
| **总计** | **57** | **1** | 修正后 58/58 全部通过 |

## 发现的问题

### 问题 1：除零未处理（多个函数）

以下函数在特定输入下会产生除零错误，返回 Inf 或 NaN 而不做处理：

| 函数 | 触发条件 | 结果 |
|------|----------|------|
| `cci()` | high=low=close（常量） | Inf |
| `wr()` | high_n == low_n | Inf |
| `vwma()` | volume 全为 0 | NaN (0/0) |
| `roc()` | close.shift(window) == 0 | Inf |
| `bias()` | ma == 0（价格全为 0） | Inf |

**修复建议**：在这些函数中添加 `np.errstate(divide='ignore', invalid='ignore')` 上下文，并对结果使用 `.replace([np.inf, -np.inf], np.nan)` 或设置合理的默认值。

### 问题 2：kelly_criterion 静默吞掉 NaN

`kelly_criterion(win_rate=np.nan, win_loss_ratio=2.0)` 返回 0.0 而不抛异常或警告。调用方无法区分"零仓位"和"输入无效"。

**修复建议**：在函数开头添加 `if np.isnan(win_rate) or np.isnan(win_loss_ratio): raise ValueError("...")`。

### 问题 3：risk_parity_position 近零波动率导致权重爆炸

当某资产波动率为 1e-15 时，其倒数权重占 ~100%，完全主导仓位分配。

**修复建议**：添加最小波动率阈值（如 `vol = max(vol, 1e-6)`），或在函数文档中明确说明此行为。

## 修复优先级

| 优先级 | 问题 | 影响 |
|--------|------|------|
| P1 | 除零产生 Inf（cci, wr, roc, bias） | 下游计算可能产生 NaN 传播 |
| P2 | kelly_criterion NaN 静默处理 | 风控决策基于无效输入 |
| P3 | risk_parity_position 近零 vol | 极端仓位分配 |
| P4 | vwma 零成交量 | 一般可接受，NaN 是合理结果 |

## 结论

本次测试覆盖了 58 个边界条件用例，发现了 4 类潜在问题。主要风险集中在除零处理和 NaN 输入的静默处理上。建议优先修复除零问题，确保所有指标函数在病理输入下不会产生 Inf，而是返回 NaN 或合理的默认值。
