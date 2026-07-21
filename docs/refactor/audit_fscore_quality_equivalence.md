# FScoreQuality 壳化等价审计报告

> 审计日期: 2026-07-15
> 审计者: strategy shell migration (P0-c1)
> 基准: `data_cache/temp/audit/strategy_shell/baselines/fscore_quality.parquet`

## 原始算法 (fscore_quality.py:31-71)

```
on_data(data, date):
  1. self._date_count += 1
  2. if _date_count % 5 != 0: return              # 每 5d 调仓，否则持仓不变
  3. for fname in factor_names:
       if fname not in data.columns: continue
       fv = data[fname].copy()
       if fname in {accrual, debt_to_equity_ratio}: fv = -fv  # 反向因子取负
       fv = (fv - fv.mean()) / (fv.std() + 1e-10)            # 横截面 z-score
       available.append(fv)
  4. if len(available) < 2: return                            # 数据保护 (<2跳过)
  5. composite = pd.concat(available, axis=1).mean(axis=1)   # 等权合成
  6. top = composite.dropna().sort_values().head(top_n=30)   # top-30 选股
  7. self._portfolio = list(top.index)
```

## 壳化声明

```python
StrategyMeta(
    name="fscore_quality",
    directional_weights={
        "f_score": 1.0, "accrual": -1.0, "grossprofit": 1.0,
        "debt_to_equity_ratio": -1.0, "current_ratio": 1.0,
    },
    standardize="zscore",
    top_k=30,
    rebalance_days=5,
    min_factors_required=2,
    weight_compose=WeightComposeSpec(op="equal"),
)
```

## 算法→壳化 对照

| 原始步骤 | 壳化字段 | 等价？ |
|---|---|---|
| 1-2. 每 5d 调仓 | `rebalance_days=5` | ✅ |
| 3. 反向因子取负 | `directional_weights` 负号 | ✅ |
| 3. 横截面 z-score | `standardize="zscore"` | ✅ |
| 4. <2 因子跳过 | `min_factors_required=2` | ✅ |
| 5. mean(axis=1) | `weight_compose=equal` | ✅ |
| 6. top-30 | `top_k=30` | ✅ |
| 7. 持仓更新 | shell 通过 `apply_rebalance_mask` + ffill | ✅ (等效) |

## 数值等价验证

- **测试数据**: 252 个交易日, 500 支股票, seed=42, 5% 随机 NaN
- **重排日期**: 51 个 (anchor=0, interval=5)
- **Jaccard 相似度 (重排日)**: 1.000
- **精确持仓匹配率**: 51/51 (100.00%)
- **最大权重差 (重排日)**: 0.000000
- **截面 score 相关性 (首日)**: 1.000000

## 结论

**PASS ✅** — shell 形式与原算法在确定性合成数据上逐日权重完全一致。

## 审计产物

- 基准权重: `data_cache/temp/audit/strategy_shell/baselines/fscore_quality.parquet`
- 元数据: `data_cache/temp/audit/strategy_shell/baselines/fscore_quality.meta.json`
- 审计脚本: `scripts/lock_strategy_baseline.py` (可复用)
