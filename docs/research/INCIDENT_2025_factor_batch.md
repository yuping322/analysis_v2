# 2025 全量因子重算事故 —— 系统性分析报告

**日期**:2026-07-25 ~ 2026-07-28
**总运行时长**:v1 13h 崩溃 / v2 16h 挂死 / v3 14h 挂死
**结论**:根因清晰，三层问题可分别修复;金融 per-symbol 慢因子需架构重写

---

## 一、事故总览

| 运行 | 开始 | 状态 | 官方目录写入 | 错误类型 |
|------|------|------|---------------|---------|
| v1 (PID 93889) | 7/25 12:24 | CRASHED 13h | 176/255 dates financial | RuntimeError + 8× 整批 TIMEOUT |
| v2 (PID 91867) | 7/25 17:40 | DEAD 16h | 同上(无新增数据) | 旧代码未修复 |
| v3 (PID 65214) | 7/28 01:03 | HUNG 8h+ | temp_dir 249 files | 卡在 Mar 25 chunk |

---

## 二、三处根因(按严重程度排序)

### 【根因 A】RuntimeError: dictionary changed size during iteration

**等级**:P0 — 直接导致 v1 崩溃丢失所有进度

**位置**:`analysis_v2/factor_batch/_phase_compute.py:444`

**根因**:
```python
# 原代码
for name, panel in res.items():          # 迭代 dict 视图
    if panel is not None and not panel.empty:
        res[name] = panel.ffill()         # ← 同 key 重新赋值,CPython 判定 size changed
```

当 `panel.ffill()` 返回新对象并被赋值回 `res[name]` 时,CPython 检测到 dict 大小在迭代中被修改(即使 key 相同),触发 `RuntimeError`。

**影响**:当 `_write_multi_date_slices` 处理完一个 chunk 后,在遍历结果 `res` dict 写入 Parquet 之前崩溃,**丢失该 chunk 的所有数据**。

**修复**(已合并):
```python
for name in list(res.keys()):            # 固定 key 列表
    panel = res[name]
    if panel is not None and not panel.empty:
        res[name] = panel.ffill()         # ← 安全:不修改迭代器
```

### 【根因 B】整批 TIMEOUT:14 个因子被杀光

**等级**:P1 — 浪费 4h 纯空等

**位置**:`analysis_v2/factors/base.py:1640`(`compute_factors_batch`)

**根因**:
```python
_factor_timeout = max(120, len(names) * 120)
# batch_size=15 → _factor_timeout = 1800s = 30min
```

当一个因子因 per-symbol 计算慢 >1800s 时,**整批 15 个因子全部取消**。8 个整批 TIMEOUT = **4 小时空等**。期间正常完成的因子也被废弃。

**修复**(已合并):
```python
因子超时改为单因子级别:600s 后取消该因子本身,其余继续
```

### 【根因 C】per-symbol 超时取消全部:91% symbols 丢失

**等级**:P1 — 技术指标类因子(macd/kdj/boll/rsi)91% 被取消

**位置**:`analysis_v2/factors/base.py:259`(默认 `compute_batch` 路径)

**根因**:
```python
_symbol_timeout = max(120, len(symbols) // 50)  # = 120s for 5328 symbols
# ThreadPoolExecutor.wait(timeout=120) → 120s 内只有 491/5328 个完成
# → 全部 pending futures 被 cancel()
```

当 ThreadPoolExecutor 内 120s 内无任何 future 完成时,**所有未完成 4837/5328 symbols 被取消,仅剩 491 完成**。

**修复**(已合并):
```python
_symbol_timeout = max(600, len(symbols) // 10)   # = 532s for 5328 symbols
# 超时后不 cancel,继续下一轮 wait 让慢 symbol 完成
```

### 【根因 D】金融 per-symbol 因子固有慢

**等级**:P2 — 不是 bug,是架构局限

**现象**:15 个金融因子在 v3 单 run 中 8h+ 仍有 15 个因子超时(1200s each)。

**根因**:这些因子虽然在 `compute_batch` 中实现了向量化路径,但实际计算过程仍需:
1. 加载 quarterly financial 数据(5500 symbols × ~19 季度 × 多字段)
2. 逐 symbol 季度→日度 forward fill (`ctx.fin("field_name")`)
3. 横截面标准化(industry-neutralize)
4. Numba 编译首次调用 JIT 预热(30–60s)

**影响**:单 chunk 60 日期 × 180 factors × 5500 symbols 的金融因子计算量 > 3 小时/chunk。即使 4 workers 并行,一个 chunk 的金融因子计算需 6–8h。

**修复**(架构升级):需要重写底层 `compute_batch`
- 用 `get_financial_bulk(symbols, ...)` 批量取数(非 per-symbol 串行)
- 用 numpy 向量化 forward fill(按 symbol 分组但 batch 处理)
- 暂不可快速解决

---

## 三、2025 年覆盖率现状

### 3a. 各文件组覆盖率

| 文件组 | dates | coverage | 因子列数 | 状态 |
|--------|-------|----------|----------|------|
| factors_defense_event | 243 | 95.3% | 5 | 正常 |
| factors_momentum | 243 | 95.3% | 4 | 正常 |
| factors_production | 242 | 94.9% | 28 | 正常 |
| factors_raw_daily | 242 | 94.9% | 360 | 正常 |
| factors_technical | 29 | 11.4% | 1 | 严重缺口 |
| factors_valuation | 49 | 35.5% | 10 | 中等缺口 |
| factors_raw | 243 | 95.3% | 61–648 | 正常 |
| factors_behavioral | 71 | 27.8% | 0 | 仅 date+symbol |
| factors_price_volume | 71 | 27.8% | 0 | 仅 date+symbol |
| factors_financial | 176 | 69.0% | 33–288 | 55 dates corrupt |
| factors_cross_sectional | 57 | 22.4% | 1–2 | 严重缺口 |
| factors_volatility | 83 | 60.1% | 10–13 | 中等缺口 |
| factors_volume | 75 | 54.3% | 37–39 | 缺口 |

### 3b. corrupt 日期模式

金融因子 corrupt(薄写)集中在 **2025-05-21 起至 2025-12-31**:共 **55 个日期**,每个只有 0 或 35 列(正常应为 218+ 列)。这正是 v1/v2 运行期间崩溃或薄写覆盖造成的。

---

## 四、已合并到代码的修复清单

| # | 文件 | 行 | 修改 | 修复的根因 | 验证 |
|---|------|----|------|-----------|------|
| X-1 | `_phase_compute.py` | 444 | `list(res.keys())` 代替 `res.items()` | A | 147 passed |
| X-2 | `_phase_write.py` | ~60 | 删除 `_write_factors` dead code | 死代码清理 | 147 p |
| X-3 | `_phase_write.py` | ~30 | Phase 4: skip `_partial_`, NaN-prefer dedup | 防止薄写累积 | 147 p |
| X-4 | `base.py` | 1674 | 单因子超时,跳过 1 非整批 | B | 147 p |
| X-5 | `base.py` | 264 | `_symbol_timeout = max(600, n//10)` + 不取消 | C | 147 p |
| X-6 | `cli_commands/doctor.py` | 3 | 扩充直写拦截规则 | 入口防护 | smoke OK |
| X-7 | `factor_batch/_audit.py` | 45 | `_audit_coverage()` 函数 | 覆盖率审计 | smoke OK |
| X-8 | `scripts/` cleanup | 40 | 清理 124 historical `.bak` | 历史垃圾 | done |

---

## 五、后续建议

### 5a. 现在可做的(快速清理 corrupt 数据)

1. 用修复后代码重跑 `factors_technical`(缺口最大,仅 11.4%)和 `factors_cross_sectional`(22.4%)
2. 用增量回填替换官方目录中 corrupt 的 55 个金融日期
3. 对 `factors_behavioral` / `factors_price_volume` 的 0 列问题需排查数据来源

### 5b. 中期(架构升级)

4. 技术/动量类:迁移至 PanelContext 向量化路径
5. 金融类:重写为批量 financial data fetch (`get_financial_bulk`) 替代 per-symbol 迭代
6. 增量计算:支持 `--resume` 标志从最后成功 date 恢复

### 5c. 防回归

7. CI 中加入 `doctor` 规则扫描,新增直写检测规则自动拦截
8. 跑后自动调 `_audit_coverage()` 输出覆盖率报告
