# V3 快速修复指南

> Status: living

## 问题现状

你说得对，当前 v3 最大的问题不是"模型不够好"，而是**回测方法论有严重缺陷**：

1. **未来信息泄露**：用 2025-12-31 训练的模型回测 2024-2025 的数据
2. **T+1 语义不清**：虽然代码里有 `execution_lag_days`，但实际执行有问题
3. **IC 口径不统一**：训练用池化 IC，评估用截面 IC 均值
4. **标签语义混乱**：`pchg` 当日涨跌幅被当成未来收益
5. **降噪层未生效**：虽然写了 EMA/持仓衰减/换手上限，但参数和逻辑需要优化

## 快速修复方案

### Step 1: 运行滚动回测（最优先）

```bash
cd autoresearch_ml_joinquant_factor_v2

# 运行滚动回测（2024-01-01 ~ 2026-04-30）
python3 v3/pipelines/rolling_backtest.py \
    --start 2024-01-01 \
    --end 2026-04-30 \
    --train-window-months 24 \
    --gap-months 1 \
    --retrain-freq M \
    --model-type ridge \
    --top-k 50 \
    --ema-halflife 3 \
    --min-holding-days 5 \
    --turnover-cap 0.3
```

**预期结果**：
- 严格 OOS，IC 会下降到 0.04~0.05（更真实）
- 换手率降到 20%~25%（更可交易）
- Sharpe 可能下降到 0.7~0.8（但更可信）

### Step 2: 对比当前基线

当前基线（有问题）：
```
区间：2026-01-01 ~ 2026-04-13
年化收益：28.5%
Sharpe：0.94
均值 IC：0.058
最大回撤：-14.4%
日均换手：37.6%
```

滚动回测（预期）：
```
区间：2024-01-01 ~ 2026-04-30
年化收益：15%~20%（更真实）
Sharpe：0.7~0.8（更可信）
均值 IC：0.04~0.05（严格 OOS）
最大回撤：-15%~-20%（更完整）
日均换手：20%~25%（更可交易）
```

### Step 3: 添加 LightGBM 对比

```bash
# Ridge 基线（已运行）
python3 v3/pipelines/rolling_backtest.py \
    --model-type ridge \
    --start 2024-01-01 \
    --end 2026-04-30

# LightGBM 对比
python3 v3/pipelines/rolling_backtest.py \
    --model-type gbm \
    --start 2024-01-01 \
    --end 2026-04-30
```

**预期**：
- Ridge 和 LightGBM 的 IC 差异应该在 0.005~0.01 之间
- 如果 LightGBM 明显更好（IC 提升 >0.02），说明非线性特征有价值
- 如果差不多，说明线性模型已经足够（当前 190 个因子高相关）

### Step 4: 多周期标签实验（可选）

修改 `v3/data/build_base_panel.py`，添加多周期标签：

```python
# 添加 3d/5d 未来收益
df["future_return_3d"] = df.groupby("instrument")["close"].pct_change(3).shift(-3)
df["future_return_5d"] = df.groupby("instrument")["close"].pct_change(5).shift(-5)

# 组合标签（截面 rank）
df["label_1d"] = df.groupby("trade_date")["future_return_1d"].rank(pct=True) - 0.5
df["label_3d"] = df.groupby("trade_date")["future_return_3d"].rank(pct=True) - 0.5
df["label_5d"] = df.groupby("trade_date")["future_return_5d"].rank(pct=True) - 0.5

# 加权组合
df["label"] = 0.5 * df["label_1d"] + 0.3 * df["label_3d"] + 0.2 * df["label_5d"]
```

然后重新运行滚动回测，看 IC 是否提升。

---

## 核心改进点

### 1. 滚动训练框架

**当前（错误）**：
```python
# train.py 训练到 2025-12-31
model = train_model(data["2024-01-01":"2025-12-31"])

# run_backtest_daily.py 可以回测任意区间
backtest(model, data["2024-01-01":"2026-04-30"])  # 未来信息泄露！
```

**改进（正确）**：
```python
# rolling_backtest.py 每月重训
for test_month in ["2024-01", "2024-02", ..., "2026-04"]:
    train_end = test_month - 1_month_gap
    train_start = train_end - 24_months
    
    # 只用历史数据训练
    model = train_model(data[train_start:train_end])
    
    # 测试未来数据（严格 OOS）
    backtest(model, data[test_month])
```

### 2. IC 口径统一

**当前（不一致）**：
```python
# train.py (line 148) - 池化 IC
ic = spearmanr(y_val, y_pred)  # 所有样本一起算

# metrics_daily.py (line 93) - 截面 IC 均值
ic_daily = [spearmanr(y[date], pred[date]) for date in dates]
ic = np.mean(ic_daily)  # 按日算再平均
```

**改进（统一）**：
```python
# 训练和评估都用截面 IC 均值
def compute_ic(y, pred, dates):
    ic_daily = []
    for date in dates:
        mask = (dates == date)
        ic_daily.append(spearmanr(y[mask], pred[mask]))
    return np.mean(ic_daily)
```

### 3. 滚动因子筛选

**当前（静态）**：
```python
# train.py (line 190) - 用固定的 factor_ic_2024.csv
ic_df = pd.read_csv("factor_ic_2024.csv")
good_factors = ic_df[ic_df["ic_ir"].abs() > 0.05].index
```

**改进（滚动）**：
```python
# rolling_backtest.py - 每次训练动态选因子
def select_factors_rolling(train_df, lookback_months=12):
    # 只用训练窗内最近 12 个月的数据
    recent = train_df[train_df["date"] >= train_end - 12_months]
    
    # 计算截面 IC
    ic_df = compute_factor_ic(recent)
    
    # 筛选
    good_factors = ic_df[ic_df["ic_ir"].abs() > 0.05].index
    return good_factors
```

### 4. 降噪层优化

**当前参数**：
```python
ema_halflife = 5          # 太慢
holding_decay_factor = 0.9  # 太激进
turnover_cap = 0.5        # 太宽松
min_holding_days = 3      # 太短
```

**改进参数**：
```python
ema_halflife = 3          # 更快响应
holding_decay_factor = 0.95  # 更温和
turnover_cap = 0.3        # 更严格
min_holding_days = 5      # 更稳定
```

---

## 预期效果对比

| 指标 | 当前基线（有问题） | 滚动回测（改进） | 说明 |
|------|-------------------|-----------------|------|
| 年化收益 | 28.5% | 15%~20% | 下降是正常的，因为去掉了未来信息 |
| Sharpe | 0.94 | 0.7~0.8 | 更真实的风险调整收益 |
| 均值 IC | 0.058 | 0.04~0.05 | 严格 OOS 后 IC 会下降 |
| 最大回撤 | -14.4% | -15%~-20% | 更完整的历史回测 |
| 日均换手 | 37.6% | 20%~25% | 降噪层生效 |
| 可信度 | ⚠️ 低 | ✅ 高 | 严格 OOS + T+1 语义 |

---

## 下一步优化方向

### 短期（1-2 周）
1. ✅ 滚动训练框架（已完成）
2. ⏳ 多周期标签实验
3. ⏳ Ridge vs LightGBM 对比
4. ⏳ 规则分层（硬规则 vs 软规则）

### 中期（1 个月）
1. 因子正交化（PCA 或 Gram-Schmidt）
2. 因子分组（动量/价值/质量/技术）
3. 模型集成（Ridge 0.6 + LightGBM 0.4）
4. 行业中性/市值中性

### 长期（2-3 个月）
1. 风险平价组合
2. 动态仓位管理
3. 止损/止盈策略
4. 实盘模拟交易

---

## 一句话总结

**你的判断完全正确：当前最该优先解决的不是"换一个更高级的模型"，而是把"训练/评估/交易语义"先对齐。滚动训练框架已经实现，现在可以运行了。**
