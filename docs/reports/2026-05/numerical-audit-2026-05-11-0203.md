# 数值稳定性审计 — 待修复问题

> Status: frozen

**审计日期**: 2026-05-11
**审计范围**: price_volume_factors.py, fundamental_factors.py, factor_postprocess.py, metrics_daily.py, ic_core.py, signal_builder.py
**最后更新**: 2026-05-12（已修复项已移除）

---

## 未修复：波动率因子 Rolling std 零除数风险

| 属性 | 值 |
|------|-----|
| **严重等级** | **P1** |
| **位置** | `ml/v3/factors/price_volume_factors.py:30-35`, `compute_vol_20d:65-69`, `compute_vol_60d:72-78` |

**问题**: `.rolling(window, min_periods=window//2).std()` 在窗口内所有值相同时返回 0（而非 NaN）。若后续计算依赖该值（如作为除数），可能产生 inf。

```python
def _rolling_vol(df, window):
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(lambda s: s.pct_change().rolling(window, min_periods=window//2).std())
    )
```

当 pct_change 全为 0 时（恒定价格），std() 返回 0.0。

**修复方案**: 对 std() 结果替换零值

```python
.std().replace(0, np.nan)
```

---

## 已修复项（从本文档移除）

| 问题 | 修复位置 | 说明 |
|------|---------|------|
| signal_builder halflife=0 | `ml/v3/signals/signal_builder.py:35-36` | 入口校验 `if halflife <= 0: raise ValueError` |
| MA 字符串类型强制转换 | `indicators/indicators.py:18-23` | 新增 `_check_numeric()` 类型校验 |
| BaoStock 返回类型违规 | `baostock_adapter.py:647` | 返回 `[]` 而非 `pd.DataFrame()` |
| MACD 单元素返回 0 | `indicators/indicators.py:98-100` | `len(close) < slow` 返回 NaN |
| JoinQuant 缺 count 参数 | `joinquant_adapter.py:857` | 补充参数 |
| FactorCacheManager 参数透传 | `core/cache/manager.py` | 暴露 `raise_on_error` 和 `max_age_seconds` |
| FactorRegistry docstring | `factors/base.py:809-813` | 补充 Raises 文档 |
| wr() 参数名不一致 | `indicators/indicators.py:269-275` | 同时支持 `window` 和 `period` |
| _serial 参数暴露 | `factors/base.py` | 已移除 |

---

**审计完成**: 2026-05-11 02:03 UTC | **文档清理**: 2026-05-12
