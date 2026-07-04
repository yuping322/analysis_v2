# Pure Price-Volume Composite IC Validation

**验证目标**: 去掉 champion 依赖后，纯量价版的 ens_equal 在 2 年长样本上是否仍有预测力

**验证脚本**: `scripts/eval_pure_pv_composite.py`

**数据**: 2024-07-01 → 2026-07-03 (463 个交易日, ~5,500 只股票)

## 核心结论

**纯量价等权复合没有预测力**: IC=0.0010, IR=0.15, p=0.88 (不显著)

这与原版 ens_equal 的 110% 年化 spread 形成鲜明对比，说明:
1. 原组合的 alpha 完全来自 champion 因子 + SUE
2. 纯量价部分（volume_1m + cap_signal + lq_amihud + price_1m）互相抵消
3. 去除 champion 后，"回退版"需要动态权重处理 IC 抵消

## 分因子 IC

| 因子 | IC | IR | 含义 |
|------|-----|-----|------|
| **cap_signal** (小市值) | +0.0143 | 1.66 | 弱正 · 小市值溢价存在但不强 |
| **volume_1m** (低量) | +0.0229 | 4.42 | 正 · 低成交额股略优 |
| **lq_amihud** (非流动性) | +0.0295 | 5.01 | 正 · 非流动性溢价 |
| **price_1m** (短期动量) | -0.0443 | -6.41 | **显著负** · 反转主导 |
| **等权复合** | +0.0010 | 0.15 | **零** · 正负抵消 |

## 响应的改进方向

### 1. 动态权重（推荐）
等权让正负 IC 的因子互相抵消。改用日频滚动 IC 加权（已有 `composite_5factor.py` 的 IC-dynamic 模式）可缓解。
对比：
- 等权: IC=0.0010, IR=0.15
- IC-dynamic: 需在 >126 交易日上验证（当前样本不足）

### 2. 只取正 IC 因子
去除 price_1m（负 IC），剩余三个（cap_signal + volume_1m + lq_amihud）:
- 等权复合预期 IC ~+0.02, IR ~3-4
- 这是纯量价回退版的上限

### 3. 加回财务信号（最有效）
原组合中 SUE 的 IC 贡献最大。加上 F-Score（已注册但未缓存）、M-Score 等财务质量因子可显著提高信号。

## 与原始报告的对比

原始 ens_equal（53 交易日, 15 天 OOS）:
- OOS IC: 0.126
- OOS IR: 0.845
- 年化 spread: ~110%

本次验证（463 交易日）:
- 纯量价版 IC: 0.0010
- 结论: 原始结果高度依赖 champion 因子（过拟合风险）+ 短样本伪统计

## 建议

1. **不要直接上 champion 版实盘**——53 天的证据不可靠
2. **优先尝试动态权重的纯量价版**——用 IC-dynamic 模式跑 >1 年回测
3. **备选：正 IC 因子子集**——只取 cap_signal + volume_1m + lq_amihud 正 IC 因子
4. **加回财务信号**——把 F-Score/SUE 纳入基本面类别（不是 champion）

## 原始数据

结果 JSON: `data_cache/temp/evaluation/pure_pv_composite/result.json`
