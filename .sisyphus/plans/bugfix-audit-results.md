# Bug 修复计划 — 全项目审计结果

## 修复清单

### 1. MFI 除零 — indicators/indicators.py:383
**替换**：
```python
mfi_value = 100 - (100 / (1 + positive_mf / negative_mf))
```
**改为**：
```python
ratio = np.where(
    negative_mf == 0,
    np.where(positive_mf == 0, 1.0, np.inf),
    positive_mf / negative_mf,
)
mfi_value = 100 - (100 / (1 + ratio))
```

### 2. ADX 除零 — indicators/indicators.py:527-530
**替换**：
```python
plus_di = 100 * smoothed_plus_dm / smoothed_tr
minus_di = 100 * smoothed_minus_dm / smoothed_tr
dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
```
**改为**：
```python
plus_di = np.where(smoothed_tr == 0, 0.0, 100 * smoothed_plus_dm / smoothed_tr)
minus_di = np.where(smoothed_tr == 0, 0.0, 100 * smoothed_minus_dm / smoothed_tr)
di_sum = plus_di + minus_di
dx = np.where(di_sum == 0, 0.0, 100 * abs(plus_di - minus_di) / di_sum)
```

### 3. price_position _max_dd 除零 — price_position.py:133
**替换**：
```python
dd = (x - cummax) / cummax
```
**改为**：
```python
dd = np.where(cummax == 0, 0.0, (x - cummax) / cummax)
```

### 4. gs_quant 除零 — gs_quant.py:197,204
**gs_max_drawdown:197**：
```python
dd = np.where(cummax == 0, 0.0, (prices - cummax) / cummax)
```
**gs_drawdown_series:204**：
```python
return np.where(cummax == 0, 0.0, (prices - cummax) / cummax)
```

### 5. data_loader 静默吞没 — daily_job/data_loader.py
10 处 `except Exception: pass` → 改为 `except Exception: logger.warning("msg")`。
先读取文件确认行号，然后用 `# type: ignore[unused-ignore]` 或在 except 前加 `# noqa` 或在 except 块内加 `logger.warning()`。

### 6. intraday_pattern 静默吞没 — factors/intraday_pattern.py:64
`logger.debug(...); pass` → `logger.warning(...)`

### 7. events 静默吞没 — signals/events.py:217
`except Exception: pass` → `except Exception: logger.warning("events: near_high_boost failed, defaulting to 1.0")`

### 8. lock 资源泄漏 — core/lock.py:32
`open()` 移入 `with` 语句或 try/finally 确保关闭。

## 执行方式
将以上修复用 task() 派发给子 agent 逐一修改。
