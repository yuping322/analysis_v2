# Git Review 2026-06-19

**分析时间段**: 2026-05-26 → 2026-06-08 (最近 10 个提交)
**分析日期**: 2026-06-19
**提交数量**: 10
**main 分支状态**: 最后提交 710d641 (Jun 8), 已 11 天未更新

---

## 提交概览

| # | Hash | 日期 | 消息 | 文件数 | +行 | -行 |
|---|------|------|------|--------|-----|-----|
| 1 | `710d641` | Jun 8 | er | 19 | +3106 | -30 |
| 2 | `c81202b` | Jun 8 | er | 52 | +8421 | -454 |
| 3 | `7d82418` | Jun 6 | ere | 23 | +7066 | -30 |
| 4 | `147b36b` | Jun 6 | Merge factor-validation | 56+ | merge | merge |
| 5 | `238382e` | Jun 6 | merge: 因子验证修复 | 100+ | large | large |
| 6 | `07b6991` | May 29 | dr | 72 | +19076 | -62 |
| 7 | `7a674c9` | May 28 | dr | 5 | +2064 | -8 |
| 8 | `92e6904` | May 27 | eee | 4 | +59 | -25 |
| 9 | `ea3d17e` | May 27 | e | 3 | +202 | -3 |
| 10 | `f509c01` | May 26 | e | 6 | +1312 | -2 |

**总计**: ~290+ 文件变更, ~41,000+ 行新增, ~600+ 行删除

---

## P0 — 严重问题

### 1. scripts/ 中大量硬编码用户路径 (c81202b)

20+ 个脚本包含 `/Users/fengzhi/` 或 `/Users/yuping/` 硬编码路径,这是**第三次出现此问题**（此前 git-review-2026-06-11 已标记为 P0）。

涉及的脚本包括:
- `scripts/agent1_hs300_analysis.py`, `scripts/agent5_k8_eval.py`, `scripts/agent6_k12_eval.py`
- `scripts/agent10_integrate_v2.py`, `scripts/agent10_integrate_v3.py`
- `scripts/analyze_stocks_track.py`, `scripts/analyze_stocks_track_v2.py`
- `scripts/backtest_robotics_signal.py`, `scripts/full_oos.py`, `scripts/oos_250d_factor_ic.py`
- `scripts/rolling_oos_60d.py`, `scripts/verify_v3_forward.py`
- `scripts/research/agent9_cycle_eval.py`, `scripts/debug/*.py`

这些脚本在任何其他机器或用户环境下都会直接崩溃。应全部替换为 `Path(__file__).resolve().parents[1]` 或使用 `core.config` 中的路径常量。

**风险**: 脚本不可移植,任何环境变更都会导致静默失败或错误数据。

### 2. ic_half_life 语义变更:不可估返回 0 而非上界 (c81202b, 710d641)

两个提交共同改变了 `ic_half_life` 的行为:

- **c81202b**: 将整个实现从指数衰减拟合重写为 Spearman 自相关 + 线性插值。旧版在几乎所有带噪声序列上 r-squared < 0.1 时返回 0,新版在 lag=[1,2,3,5,10,20] 上计算自相关。
- **710d641**: 进一步修改边界行为 — lag=1 处 ACF ≤ 0.5 时返回 0（此前返回 lag=1）,所有 lag 处 ACF > 0.5 时返回 0（此前返回最后 lag=20）。

`ic_half_life` 被 `a_plus_grader.py` 的 `_safe_half_life` 和 grading 管线直接使用。对于具有强持续自相关的因子（如低换手率价值因子）,新版会返回 0 而非 20,导致这些因子在半衰期维度上被判定为不合格。

此外,`min_ic_half_life` 默认阈值同时从 10→0（balanced preset）,这意味着半衰期检查基本被禁用 — 即使半衰期返回 0,检查仍然通过。这是双重语义变更,应明确记录或分离为独立改动。

**风险**: 下游 A+ 评分结果可能大幅变化,已有冠军因子可能被错误降级。

### 3. FactorEvalResult.to_dict() 字段别名移除 — API 破坏 (710d641)

```python
# 旧版
def to_dict(self) -> dict[str, Any]:
    d = asdict(self)
    d["spread_top_bottom"] = d.pop("regime_spread")  # 别名
    return d

# 新版
def to_dict(self) -> dict[str, Any]:
    return asdict(self)  # 无别名
```

任何通过 `result.to_dict()["spread_top_bottom"]` 访问的代码（包括序列化/反序列化管线）现在会收到 KeyError。CLAUDE.md 中没有提到此变更的迁移路径。

**风险**: 生产管线中依赖此键的消费者会静默失败或崩溃。

### 4. APlusCriteria 默认值静默降级 + preset 默认变更 (7d82418, c81202b)

两个提交合起来产生了三层静默变更:

1. **7d82418**: 添加了 `criteria_preset` 字段,默认值为 `"balanced"`。`__post_init__` 在构造后自动调用 `from_preset`,**覆盖**用户传入的任何 `a_plus` 值（除非 `criteria_preset="custom"`）。

2. **c81202b**: 将 `APlusCriteria` 的类级别默认值从严格改为宽松:
   - `min_total_score`: 95→85
   - `min_ir_per_year`: 0.5→0.3
   - `min_anti_overfit_score`: 100→75
   - `min_ic_half_life`: 10→0
   - `min_pools_passed`: 3→2
   - `min_nw_p_value`: 0.01→0.05

3. **from_preset("strict")** 也未恢复原始严格值 — 新的 "strict" 是 90/0.5/75/3/3/0.3/0.01,低于旧的默认值。

综合效果:所有现有代码中 `AlphaLabConfig()` 或 `APlusCriteria()` 获得的是大幅放宽的阈值,导致更多因子通过 A+ 筛选。这对生产冠军因子选择有直接影响。

**风险**: 因子质量门控被实质性削弱,可能产生虚假 A+ 冠军因子。

### 5. DuckDB 超时后不再关闭连接 (92e6904)

`_execute_with_timeout` 中移除了超时后的 `conn.close()`:

```python
# 旧版
except _FuturesTimeoutError:
    conn.interrupt()
    try:
        conn.close()
    except Exception:
        pass
    raise TimeoutError(...)

# 新版
except _FuturesTimeoutError:
    conn.interrupt()
    raise TimeoutError(...)
```

动机是避免 "cannot schedule new futures after interpreter shutdown",但后果是超时的连接保持打开状态。如果查询持有写锁或在事务中途,这可能导致后续查询死锁或 DuckDB 文件损坏。

`_QUERY_EXECUTOR` 共享线程池（同提交引入）加剧了此问题 — 超时的 future 不会被 cancel,如果 future 最终完成,它会在已 interrupt 的连接上执行 `fetchdf()`,产生不可预测的行为。

**风险**: 生产环境中 DuckDB 查询超时可能导致数据库文件损坏或管线卡死。

---

## P1 — 高优先级

### 6. 根目录散落脚本文件 (07b6991)

以下脚本直接放在项目根目录而非 `scripts/`:

- `factor_random_sample_validation.py` (354 行)
- `factor_sample_validation.py` (368 行)
- `factor_sample_validation_simple.py` (200 行)
- `factor_sample_validation_vm.py` (170 行)
- `factor_validation_lightweight.py` (282 行)
- `numerical_audit_standalone.py` (685 行)
- `numerical_audit_test.py` (279 行)
- `numerical_audit_test_real.py` (428 行)
- `numerical_audit_test_warning.py` (126 行)
- `numerical_stability_audit.py` (404 行)
- `numerical_stability_audit_v2.py` (272 行)

违反 CLAUDE.md 的脚本治理规范:"根目录写入需确认"、"临时调试脚本放 scripts/debug/ 用完即删"。

### 7. ST 缓存永不过期 (710d641)

`DataFetcher._st_set_cache` 在首次调用 `_get_st_set()` 后设置为非 None,之后永不更新。如果 `DataFetcher` 实例在管线中被复用超过一天,ST 状态变更（摘帽/戴帽）不会被反映,导致涨跌停计算使用错误的 5% vs 10% 比率。

**建议**: 添加基于日期的缓存失效（如缓存 `_st_set_date` 并与当日比较）。

### 8. _POOL_REAL_CODES 包含可能不存在的数据源 (c81202b)

`_POOL_REAL_CODES` 将 `SMALL` 和 `A`/`AA` 映射到自身,但 `core.symbols.get_stock_pool("SMALL")` 可能没有对应的成分股数据文件。代码有 try/except 兜底到 market_cap 启发式,但每次调用都产生一次预期会失败的 I/O + warning 日志。

### 9. safe_eval.py 重复导入 (c81202b)

每个 `core.transform` 函数都单独 `from...import`,共 18 个独立导入块。如果新增/移除 transform 函数,需要手动维护这个列表。同时没有机制验证导入的函数签名是否与 AST 白名单匹配。

### 10. factor_batch/pipeline.py 曾包含合并冲突标记 (7d82418)

`_filter_existing_factors` 函数中包含 `<<<<<<< HEAD`、`=======`、`>>>>>>> merge-factor-validation` 标记 — 这些在合并提交 147b36b 中未被清理,在 7d82418 中被修复。合并冲突标记被提交意味着合并过程没有经过 `grep -r '<<<<<<<'` 检查。

---

## P2 — 中优先级

### 11. docs/ 目录充斥中间产物

提交 07b6991 和 710d641 向 `docs/` 添加了 40+ 个文件,其中许多是带时间戳的中间输出:

- `docs/factor-validation-2026-06-07-2325.md`, `...-2341.md`, `...-2343.md`, `...-2344.md` — 同一晚的 4 个版本
- `docs/numerical-audit-2026-05-28-1508.md`, `...-1609.md`, `...-1700.md`, `...-1906.md`, `...-2306.md` — 同一天的 5 个版本
- `docs/api-contract-audit-2026-05-29-*.md` — 同一天的 5 个版本

这些应该合并为最终版本,中间版本不应提交。

### 12. 空文件被提交 (c81202b)

`docs/test_2` 和 `docs/test_writable_2` 是 0 字节的空文件,似乎是测试文件系统可写性的临时产物。应删除。

### 13. 提交信息不可读

所有 10 个提交使用无意义消息: "er" (3次), "e" (2次), "dr" (2次), "eee", "ere"。这使得 `git log --oneline` 完全无法用于理解变更历史。按照 CLAUDE.md 的开发规范,提交信息应描述实际变更内容。

### 14. `format="mixed"` 未来兼容性风险

`pd.to_datetime(..., format="mixed")` 在 ea3d17e 和 92e6904 中被引入。这是 pandas 2.0 引入的临时参数。pandas 文档注明此参数可能在未来版本中被移除。应考虑将日期列标准化为统一格式,而非依赖 `format="mixed"`。

---

## P3 — 低优先级

### 15. 临时文件被提交

`docs/git-review-2026-05-28.md.tmp` 是临时文件（`.tmp` 扩展名）,不应在版本控制中。

### 16. numerical_audit_temp.py 不应在 docs/ 下

`docs/numerical_audit_temp.py` (623 行) 是一个 Python 脚本但放在 `docs/` 目录下。应移至 `scripts/debug/` 或删除。

---

## 模块影响分布

| 模块 | 涉及提交 | 变更性质 |
|------|----------|----------|
| `ml/alpha_lab/` | 710d641, c81202b, 7d82418, 238382e | 重构: safe_eval、pipeline、grading、config — 管线核心变更 |
| `core/ic_core.py` | 710d641, c81202b | 重写: ic_half_life 算法完全替换 |
| `core/store/duckdb.py` | 92e6904, 7a674c9 | 修复: 共享线程池、超时处理、interpreter shutdown |
| `data_download/fetcher.py` | 710d641, c81202b | 新增: ST 检测、auto-update CLI |
| `factors/base.py` | 92e6904, 7a674c9, ea3d17e | 修复: ThreadPool 毒化恢复、date 解析 |
| `evaluation/` | f509c01 | 新增: AntiOverfitDetector |
| `factor_batch/` | 7d82418, 92e6904 | 修复: 合并冲突清理、session 生命周期 |
| `scripts/` | c81202b | 新增: 20+ 脚本（含路径硬编码） |
| `tests/` | 710d641, c81202b, 7d82418, 07b6991 | 新增: 大量测试文件 |
| `docs/` | 710d641, c81202b, 07b6991, 7a674c9 | 新增: 40+ 文档（含中间产物） |

---

## 与历史 P0 的关联

| 历史 P0 | 状态 | 本次关联 |
|----------|------|----------|
| 硬编码用户路径 (Jun 11) | **未修复,再次出现** | c81202b 中 20+ 脚本仍有 `/Users/fengzhi/` |
| ic_half_life 语义变更 (Jun 17) | **仍在演进** | 本次继续修改边界条件 |
| safe_eval None-silence (Jun 11) | **已修复** | safe_eval.py 正确返回 None + 日志 |
| ST limit-ratio fix (Jun 11) | **已修复** | `_limit_ratio_with_st` 正确实现 5% |
| FactorEvalResult.to_dict 字段别名 (Jun 17) | **本次移除** | 别名被删除,API 破坏 |
| A+ thresholds 静默降低 (Jun 11) | **进一步恶化** | 默认值再次降低 + preset 自动覆盖 |
| add-then-delete 模式 (Jun 11) | **仍存在** | pool_grader 中本地 helper 被删除改用导入 |

---

## 建议行动

1. **立即**: 修复 scripts/ 中所有硬编码路径,使用 `Path(__file__).resolve().parents[1]` 或 `core.config` 常量
2. **立即**: 为 `ic_half_life` 语义变更添加版本标记或配置开关,记录新旧行为的差异
3. **立即**: 恢复 `FactorEvalResult.to_dict()` 中的 `spread_top_bottom` 别名（标记 deprecated 而非直接删除）
4. **高优**: 审查 APlusCriteria 的默认 preset 选择 — "balanced" 是否应为生产默认
5. **高优**: 验证 DuckDB 超时后不关闭连接不会导致写锁残留
6. **中优**: 清理 docs/ 中的中间产物,删除空文件和 .tmp 文件
7. **中优**: 将根目录脚本迁移到 `scripts/` 下
8. **低优**: 为 ST 缓存添加基于日期的失效机制
