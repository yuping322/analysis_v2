# V3 滚动训练回测设计方案

> Status: living

## 问题诊断

当前 v3 存在 5 个核心问题，导致回测结果不可信：

### 1. 未来信息污染（最严重）
- `train.py` 训练到 2025-12-31，然后 `run_backtest_daily.py` 可以回测任意历史区间
- 这相当于用未来训练好的模型去打过去的数据，完全违背 OOS 原则
- **影响**：回测 IC 和收益率都会被严重高估

### 2. 天级约束未接入主链路
- `DailyConfig` 定义了 `execution_lag_days`、`min_holding_days`、`turnover_cap_daily`
- 但 `run_backtest_daily.py` 的主循环虽然调用了这些约束，但 `engine_daily.py` 的 T+1 语义实现有问题
- **影响**：当前日均换手 37.6% 偏高，实际交易成本会更大

### 3. 训练 IC 和评估 IC 不一致
- 训练时：`train.py` line 148 对整个验证集池化后算一次 `spearmanr(y_val, y_pred)`
- 评估时：`metrics_daily.py` line 93 按日算截面 IC 再求均值
- **影响**：训练目标和考核口径不统一，模型优化方向错误

### 4. 标签语义混乱
- `ingest_daily.py` 把 v2 的 `pchg` 映射成 `future_return_1d`
- 但 `pchg` 是当日涨跌幅代理，不是严格的 T+1 未来收益
- **影响**：模型被脏标签带偏，预测能力下降

### 5. 降噪层未接入
- `signal_builder.py` 的 EMA 平滑和持仓衰减已实现
- `rebalance.py` 的最小持有期和换手上限已实现
- 但主 pipeline 虽然调用了，但参数配置和执行逻辑需要优化
- **影响**：信号噪声大，换手率高

---

## 改进方案

### 核心原则
1. **严格 OOS**：滚动训练，每次只用历史数据，测试未来数据
2. **T+1 语义**：T 日决策 → T+1 日执行 → T+1 日收益
3. **IC 口径统一**：训练和评估都用截面 IC 均值
4. **多周期标签**：不死磕 1d，用 3~5 天持有期 alpha
5. **降噪优先**：EMA + 持仓衰减 + 换手上限

### 实施步骤

#### Step 1: 滚动训练框架（最优先）
创建 `v3/pipelines/rolling_backtest.py`：
- 每月或每季重训一次
- 训练窗口：过去 24 个月
- Gap：1 个月（防止数据泄漏）
- 测试窗口：下一个月
- 严格保证 `train_end < test_start`

```python
# 伪代码
for test_month in test_period:
    train_end = test_month - gap_months
    train_start = train_end - train_window_months
    
    # 训练模型（只用历史数据）
    model = train_model(data[train_start:train_end])
    
    # 测试（严格 OOS）
    test_data = data[test_month]
    predictions = model.predict(test_data)
```

#### Step 2: 多周期标签
修改 `v3/data/build_base_panel.py`：
- 添加 `future_return_3d`、`future_return_5d`
- 组合标签：`label = 0.5*rank(ret_1d) + 0.3*rank(ret_3d) + 0.2*rank(ret_5d)`
- 或者主标签用 5d，但每天更新信号

#### Step 3: IC 口径统一
修改 `v3/ml/model_training.py`：
- Walk-Forward 验证时，按日算截面 IC 再求均值
- 与 `metrics_daily.py` 保持一致

```python
# 当前（错误）
ic = spearmanr(y_val, y_pred)  # 池化所有样本

# 改进（正确）
ic_daily = []
for date in val_dates:
    day_y = y_val[date_mask]
    day_pred = y_pred[date_mask]
    ic_daily.append(spearmanr(day_y, day_pred))
ic = np.mean(ic_daily)
```

#### Step 4: 滚动因子筛选
修改 `v3/train.py`：
- 每次训练时，只用训练窗内最近 12 个月的 IC/ICIR/覆盖率来选因子
- 不再用静态的 `factor_ic_2024.csv`

```python
# 当前（静态）
ic_df = pd.read_csv("factor_ic_2024.csv")
good_factors = ic_df[ic_df["ic_ir"].abs() > 0.05].index

# 改进（滚动）
train_data_recent = train_data[train_data["trade_date"] >= train_end - pd.DateOffset(months=12)]
ic_df = compute_factor_ic(train_data_recent)
good_factors = ic_df[ic_df["ic_ir"].abs() > 0.05].index
```

#### Step 5: 降噪层优化
修改 `v3/pipelines/run_backtest_daily.py`：
- EMA halflife 从 5 调到 3（更快响应）
- 持仓衰减 decay_factor 从 0.9 调到 0.95（更温和）
- 换手上限从 0.5 调到 0.3（更严格）
- 最小持有期从 3 天调到 5 天（更稳定）

#### Step 6: 规则分层
修改 `v3/rules/rule_registry.py`：
- 硬规则：ST、停牌（直接过滤）
- 软规则：risk_flag、涨跌停（单独监控 alpha 损耗，不一刀切）

---

## 实施优先级

### P0（立即做）
1. **滚动训练框架**：`rolling_backtest.py`
2. **T+1 语义修复**：确保 `engine_daily.py` 的 execution_lag 正确工作

### P1（本周做）
3. **IC 口径统一**：训练和评估都用截面 IC 均值
4. **多周期标签**：添加 3d/5d 标签

### P2（下周做）
5. **滚动因子筛选**：每次训练动态选因子
6. **降噪层优化**：调参 + 规则分层

---

## 预期效果

### 当前基线（有问题）
- 2026-01-01 ~ 2026-04-13
- 年化收益：28.5%
- Sharpe：0.94
- 均值 IC：0.058
- 最大回撤：-14.4%
- 日均换手：37.6%

### 改进后（预期）
- 严格 OOS，IC 可能下降到 0.04~0.05（更真实）
- 换手率降到 20%~25%（更可交易）
- Sharpe 可能下降到 0.7~0.8（但更可信）
- 回撤控制更好（降噪层生效）

---

## 后续优化方向

### 模型层面
1. Ridge 作为强基线（当前已有）
2. 添加 LightGBM（非线性能力）
3. 严格 OOS 对比 Ridge vs LightGBM
4. 考虑加权集成（Ridge 0.6 + LightGBM 0.4）

### 因子层面
1. 当前 190 个因子高相关、强噪声
2. 考虑因子正交化（PCA 或 Gram-Schmidt）
3. 考虑因子分组（动量、价值、质量、技术）
4. 每组独立训练，最后集成

### 组合层面
1. 当前等权 top_k=50
2. 考虑风险平价（risk parity）
3. 考虑行业中性（industry neutral）
4. 考虑市值中性（size neutral）

---

## 一句话总结

**先把回测改成"滚动训练 + 严格 OOS + 真正 T+1 语义"，这比换模型重要 10 倍。**
