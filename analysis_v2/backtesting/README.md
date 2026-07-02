# Backtesting — 基于因子构建策略

## 标准路径：因子 → 策略

```
factors/ 产出因子面板 → evaluation/ 出评估证书 → backtesting/ 构建策略 → runner 执行
```

1. **因子计算**: `factors/` 模块产出因子面板数据
2. **评估验证**: `evaluation/` 模块（UnifiedEvaluator）生成因子评估证书
3. **策略构建**: 使用 `FactorStrategy` 或 `FactorStrategyBacktest` 将因子信号转为策略
4. **回测执行**: `single_factor_backtest` / `BacktestFramework` / `BacktestRunner` 执行回测

## 公开入口

| 模块 | 说明 |
|---|---|
| `single_factor_backtest` | 单因子回测主线 |
| `FactorStrategy` / `FactorStrategyBacktest` | 策略构建模板 |
| `BacktestFramework` | 框架级配置 |
| `BacktestRunner` | 执行器 |
| `evaluation/evaluation_backtest_bridge.py` | 桥接层（评估→回测） |
| `ml/bridge_backtest.py` | 桥接层（ML→回测） |

桥接层仅做数据转换，不得复制回测逻辑。
