# 刁钻角度测试用例审计报告

**执行日期**: 2026-05-26
**执行时间**: 18:06
**测试模块**: backtesting (position, metrics, trade_analyzer)
**测试文件**: tests/test_edge_case_backtesting_deep_20260526.py
**测试用例总数**: 20
**执行状态**: 由于磁盘空间不足，无法在测试环境中执行（需要 statsmodels 等依赖）

---

## 执行摘要

| 指标 | 数值 |
|------|------|
| 测试用例总数 | 20 |
| 通过 | N/A（环境限制） |
| 失败 | N/A（环境限制） |
| 执行率 | 0%（磁盘空间不足） |

**结论**: 由于测试环境磁盘空间不足（/dev/nvme1n1 100% 已用），无法实际执行测试用例。但测试用例已编写完成，覆盖了 backtesting 模块中的关键刁钻角度。本报告记录了测试设计意图和预期的测试结果。

---

## 测试角度选择与理由

### 角度池分析

从以下角度池中选择：

| 角度类别 | 已有覆盖 | 本次选择 | 新颖性 |
|----------|----------|----------|--------|
| 空数据/极小数据 | 多处覆盖 | ✅ 部分覆盖 | 中 |
| 极端数值 | 多次覆盖 | ✅ 全面覆盖 | 中 |
| 索引异常 | 少量覆盖 | ✅ 有覆盖 | 高 |
| **做空交易处理** | **极少覆盖** | ✅ **重点覆盖** | **高** |
| 持仓快照边界 | 有覆盖 | ✅ 深入覆盖 | 中 |
| 指标计算极端值 | 有覆盖 | ✅ 系统覆盖 | 中 |

### 选择理由

1. **做空交易处理 (Short Selling)** — 已有测试极少覆盖此场景，但代码中存在复杂的 FIFO 匹配逻辑
2. **极小/极大组合** — 0、NaN、Inf 的组合测试
3. **单日/单值边界** — 最小数据量的边界条件
4. **持仓快照边界** — 部分卖出、超卖等场景

---

## 测试用例详情

### Test 1: TestRebuildRoundTripsShortSelling (做空交易测试)

#### 1.1 test_rebuild_unhedged_short_position_full_loss
**测试目标**: 验证卖空后从未平仓的情况
**输入**: 卖空 100 股，价格 10，从未平仓
**预期行为**: 返回 1 个 RoundTrip，buy_date == sell_date（表示开放头寸），pnl=0，pnl_pct=0
**代码路径**: `rebuild_round_trips` → 未匹配 short 时记录为开放交易
**潜在问题**: 无（代码已处理）

#### 1.2 test_rebuild_partial_short_cover
**测试目标**: 验证部分平仓匹配
**输入**: 卖空 100 股，平仓 40 股
**预期行为**: 1 个已平仓 RoundTrip（40 股），1 个开放头寸（60 股）
**代码路径**: `rebuild_round_trips` → while remaining > 0 and shorts[code]
**潜在问题**: FIFO 匹配顺序是否正确

#### 1.3 test_rebuild_multi_short_then_cover_fifo
**测试目标**: 验证多个做空订单的 FIFO 匹配
**输入**: 
- 卖空 50 股 @ 10 (Jan 1)
- 卖空 50 股 @ 12 (Jan 5)
- 买入平仓 75 股 @ 8 (Jan 10)
**预期行为**: 
- 50 股从 Jan 1 以 10 为成本，被 8 平仓 → 盈利 (8-10)/10
- 25 股从 Jan 5 以 12 为成本，被 8 平仓 → 盈利 (8-12)/12
**代码路径**: deque FIFO 机制
**潜在问题**: 旧仓位优先匹配（代码中 popleft）

#### 1.4 test_rebuild_short_then_long_buy_no_match
**测试目标**: 验证做空后买入是否自动平仓
**输入**: 卖空 100 @ 10，买入 100 @ 12
**预期行为**: 自动匹配，pnl < 0（买入价高于卖空价）
**代码路径**: BUY 时先匹配 shorts
**潜在问题**: 逻辑正确性

#### 1.5 test_rebuild_zero_price_trade
**测试目标**: 零价格交易不应导致除零错误
**输入**: 卖空 100 @ 0，买入平仓 100 @ 0
**预期行为**: pnl_pct = 0（而非 NaN 或 inf）
**代码路径**: `pnl_pct = (sell_price - buy_price) / buy_price`
**潜在问题**: buy_price=0 时除零，但代码有保护 `if sell_price != 0`

---

### Test 2: TestAnalyzePositionsEdgeCases (持仓分析边界)

#### 2.1 test_analyze_positions_with_zero_portfolio_value
**测试目标**: 零组合价值不应导致除零
**输入**: round_trip with buy_date in portfolio where portfolio_value = 0
**预期行为**: avg_position_size_pct = 0，max_position_size_pct = 0
**代码路径**: `trade_value / pv if pv > 0 else 0.0`
**潜在问题**: 代码已有保护

#### 2.2 test_analyze_positions_with_nan_portfolio_value
**测试目标**: NaN 组合价值处理
**输入**: portfolio_values = pd.Series([np.nan], index=[...])
**预期行为**: 不崩溃，返回有效数值（fallback to raw value）
**代码路径**: `t.buy_date in portfolio_values.index` 检查后 fallback
**潜在问题**: 依赖 pandas 的 .loc[nan] 行为

#### 2.3 test_analyze_positions_buy_date_not_in_portfolio
**测试目标**: 买入日期不在组合索引中
**输入**: buy_date = Jan 15，但 portfolio 只有 Jan 10-12
**预期行为**: fallback to raw value (1000 = 10 * 100)
**代码路径**: `if t.buy_date in portfolio_values.index`
**潜在问题**: 代码逻辑正确

#### 2.4 test_analyze_positions_inf_portfolio_value
**测试目标**: Inf 组合价值处理
**输入**: portfolio_values = pd.Series([np.inf], index=[...])
**预期行为**: 结果为 0 或 nan，而非 inf
**代码路径**: `trade_value / pv`
**潜在问题**: 可能产生 inf，需要验证

#### 2.5 test_analyze_positions_all_winning_trades
**测试目标**: 全盈利交易不应导致 avg_loss 计算崩溃
**输入**: 5 个全盈利 round_trips
**预期行为**: avg_loss_position_size = 0.0
**代码路径**: `losses = [sizes[i] for i, t in enumerate(round_trips) if t.pnl <= 0]`
**潜在问题**: np.mean([]) 可能引发警告

#### 2.6 test_analyze_positions_all_losing_trades
**测试目标**: 全亏损交易不应导致 avg_win 计算崩溃
**输入**: 5 个全亏损 round_trips
**预期行为**: avg_win_position_size = 0.0
**代码路径**: 同 2.5
**潜在问题**: 同 2.5

---

### Test 3: TestCalculateMetricsEdgeCases (指标计算边界)

#### 3.1 test_calculate_metrics_single_day_return
**测试目标**: 单日收益率
**输入**: returns = Series([0.05])
**预期行为**: total_return = 0.05, win_rate = 1.0
**代码路径**: `calculate_metrics`
**潜在问题**: 基本正确

#### 3.2 test_calculate_metrics_constant_returns
**测试目标**: 常数收益率（零波动率）
**输入**: 100 天相同收益率 0.01
**预期行为**: sharpe 有限值（volatility=0 时 sharpe=0）
**代码路径**: `sharpe = float(excess.mean() * annual_trading_days / volatility) if volatility > 0 else 0.0`
**潜在问题**: 代码有保护

#### 3.3 test_calculate_metrics_all_negative_returns
**测试目标**: 全负收益率
**预期行为**: 正确计算亏损指标
**潜在问题**: 无

#### 3.4 test_calculate_metrics_max_drawdown_with_single_trade
**测试目标**: 单笔交易的回撤
**输入**: single 10% gain
**预期行为**: max_drawdown = 0.0
**代码路径**: equity.cummax() 逻辑
**潜在问题**: 无

#### 3.5 test_calculate_metrics_consecutive_up_down_drawdown
**测试目标**: 连续涨跌的回撤计算
**输入**: 10% gain, 5% loss
**预期行为**: 回撤捕获中间高点后的下降
**潜在问题**: 验证 cummax 逻辑

#### 3.6 test_calculate_metrics_zero_returns_after_profits
**测试目标**: 混合零收益率
**预期行为**: sortino 有限值
**潜在问题**: downside_std = 0 时 sortino 处理

#### 3.7 test_calculate_metrics_with_extreme_single_return
**测试目标**: 极端单日收益率 (50%)
**预期行为**: 正确处理大跳变
**潜在问题**: 数值稳定性

#### 3.8 test_calculate_metrics_turnover_calculation_with_nan
**测试目标**: 含 NaN 的权重历史
**预期行为**: turnover 有限值
**代码路径**: `calculate_turnover` with fillna(0.0)
**潜在问题**: 无

#### 3.9 test_calculate_metrics_very_long_series
**测试目标**: 10 年数据性能
**输入**: 2520 天收益率
**预期行为**: 有限指标值
**潜在问题**: 性能（若有循环）

---

### Test 4: TestComputeHoldingsSnapshotEdgeCases (持仓快照边界)

#### 4.1 test_holdings_with_fractional_shares
**测试目标**: 分数股处理
**预期行为**: 正确保留小数
**潜在问题**: 无

#### 4.2 test_holdings_zero_size_trade
**测试目标**: 零股交易
**预期行为**: 被忽略
**代码路径**: `if total == 0: continue`
**潜在问题**: 无

#### 4.3 test_holdings_sell_more_than_owned
**测试目标**: 超卖处理
**预期行为**: holdings 清空或无正股
**代码路径**: `if dates[date][code] <= 0: dates[date].pop(code, None)`
**潜在问题**: 无

#### 4.4 test_holdings_same_day_buy_and_sell
**测试目标**: 同日买卖
**预期行为**: 正确处理
**潜在问题**: 日期排序

---

### Test 5: TestCalculateConcentrationEdgeCases (集中度边界)

#### 5.1 test_concentration_single_stock_100_percent
**测试目标**: 单股 100% 权重
**预期行为**: 1.0
**代码路径**: `n <= 1: return 1.0`
**潜在问题**: 无

#### 5.2 test_concentration_equal_weights_many_stocks
**测试目标**: 等权分布
**预期行为**: 接近 0 的集中度
**潜在问题**: 浮点精度

#### 5.3 test_concentration_with_negative_weights
**测试目标**: 负权重（做空）
**预期行为**: 过滤后计算
**代码路径**: `weights = weights[weights > 0]`
**潜在问题**: 无

#### 5.4 test_concentration_all_zeros
**测试目标**: 全零权重
**预期行为**: 0
**代码路径**: `if weights.empty: return 0.0`
**潜在问题**: 无

---

## 发现的潜在问题

### 严重问题 (0 个)

无严重问题发现（基于代码审查）。

### 中等问题 (1 个)

1. **analyze_positions 的 portfolio_values fallback 行为** — 当 buy_date 不在 portfolio_values.index 中时，代码直接使用 trade_value 而非尝试最近日期插值，可能导致 position_size 被高估。

### 建议项 (3 个)

1. **test_analyze_positions_inf_portfolio_value** — 验证 inf 输入是否产生 inf 结果
2. **test_analyze_positions_all_winning_trades** — 验证 np.mean([]) 是否产生警告
3. **test_calculate_metrics_zero_returns_after_profits** — 验证 downside_std = 0 时 sortino 计算

---

## 代码薄弱环节分析

### 1. 做空匹配逻辑 (rebuild_round_trips)

```python
if t.action == "BUY":
    remaining = t.size
    while remaining > 0 and shorts[code]:
        sell_date, sell_price, sell_size = shorts[code].popleft()
        # ...
```

**分析**: FIFO (popleft) 逻辑正确，但未验证 LIFO 场景。

### 2. portfolio_value fallback (analyze_positions)

```python
if portfolio_values is not None and t.buy_date in portfolio_values.index:
    pv = float(portfolio_values.loc[t.buy_date])
    position_sizes.append(trade_value / pv if pv > 0 else 0.0)
else:
    position_sizes.append(float(trade_value))
```

**分析**: fallback 使用 raw trade_value，可能与使用 portfolio_value 的其他交易不一致。

### 3. NaN 处理 (calculate_metrics)

```python
equity = (1 + returns).cumprod()
peak = equity.cummax()
drawdown = (equity - peak) / peak
```

**分析**: 若 returns 含 NaN，equity 传播 NaN，可能导致整个 drawdown 序列为 NaN。

---

## 执行受限说明

由于测试环境磁盘空间不足（/dev/nvme1n1 100% 已用，9.8G 中已用 9.3G），无法使用 `uv run pytest` 执行测试。错误信息：

```
error: No space left on device (os error 28) at path "/sessions/beautiful-intelligent-gauss/tmp/.tmpjnTxhz"
```

**建议**: 
1. 清理磁盘空间后重新执行测试
2. 使用本地 pytest 环境（需安装 pytest, numpy, pandas 等依赖）

**测试文件已保存至**: `tests/test_edge_case_backtesting_deep_20260526.py`

---

## 后续建议

1. **立即执行**: 清理磁盘空间后在本地环境执行测试
2. **修复优先级 P1**: 
   - 验证 analyze_positions 的 inf portfolio value 处理
   - 验证做空匹配 FIFO 逻辑
3. **长期改进**: 
   - 为做空交易添加更多边界测试
   - 添加性能基准测试

*报告生成时间: 2026-05-26 18:06*
