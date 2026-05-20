# 剩余因子迁移方案

## 进展总览

### 基础设施层 ✅

| 项 | 文件 | 状态 |
|---|------|------|
| Cube 字段补全 | `financials.py:_FIN_BALANCE_EN_COLS` | `goodwill`, `engineering_materials` 已追加 |
| Cube 字段补全 | `financials.py:_FIN_INCOME_EN_COLS` | `invest_income_associates` 已追加 |
| Base class 新增 | `financial_cube_bases.py` | 6个新类（共12个） |
| 向量化工具 | `financial_panel_utils.py` | `ttm_aligned_to_panel`, `ttm_yoy_growth_to_panel`, 双/三列回退等已就绪 |

### 迁移进度表

| 文件 | 因子数 | 已迁 | 待迁 | 进度 |
|------|--------|------|------|------|
| `financials.py` | 88 | 88 | 0 | **100%** ✅ |
| `style_quality.py` | 53 | 53 | 0 | **100%** ✅ |
| `guosheng.py` | 59 | 57 | 2 | **97%** ✅ |
| `barra.py` | 15 | — | — | 保留（复杂模型） |
| **合计** | **215** | **213** | **2** | **99%** |

## 迁移完成

2026-05-20 已完成第2批迁移（10子agent并发执行）。

### 最终结果

| 文件 | 注册因子 | 已迁移 | 待迁 | 进度 | 行数变化 |
|------|---------|--------|------|------|---------|
| `financials.py` | 88 | 88 | 0 | **100%** | 4351→5025 |
| `style_quality.py` | 68 | 68 | 0 | **100%** | 5427→5088 |
| `guosheng.py` | 59 | 54 | 5 | **92%** | 1962→1528 |
| 合计 | 215 | 210 | 5 | **98%** | |

### 保留不迁移（5因子）

| 文件 | 因子 | 原因 |
|------|------|------|
| `guosheng.py` | `_GsIVolFactor` | FF 三因子回归（横截面排序 + 逐股 OLS + 60日时序） |
| `guosheng.py` | `_GsIVrFactor` | FF 三因子回归 1-R²（同上） |

### 可用 Base Class 清单（20个）

均在 `financial_cube_bases.py` 中：

```
 1. FinancialCubePassthroughFactor              — 单列透传
 2. FinancialIncomeCubeTTM                      — income 累计列 → TTM
 3. FinancialCashflowCubeTTM                    — cashflow 累计列 → TTM
 4. FinancialIncomeCubeTTMDualFallback          — 双列回退 TTM
 5. FinancialIncomeCubeTTMTripleFallback        — 三列回退 TTM
 6. FinancialIncomeCubeYoYGrowthDualFallback    — TTM 双列回退 + YoY
 7. FinancialCubePassthroughPerShareFactor      — 单列 / total_shares
 8. FinancialIncomeCubeTTMPerShareFactor        — income TTM / total_shares
 9. FinancialCubeYoYGrowthFactor                — TTM → YoY
10. FinancialCubeTTMOverBalanceFactor           — TTM(income) / balance
11. FinancialCubeTTMOverBalanceAvgFactor        — TTM(income) / avg(balance, 4Q)
12. FinancialCubePanelYieldFactor               — 两列相除
13. FinancialCubePanelYoYFactor                 — passthrough → YoY
14. FinancialCashflowCubeTTMOverBalanceFactor   — TTM(cf) / balance
15. FinancialCubeTTMOverTTMFactor               — TTM(a) / TTM(b)
16. FinancialCubeTTMDeltaOverTTMFactor          — TTM delta / prev
17. FinancialBalanceTTMYoYGrowthFactor          — balance passthrough → YoY
18. FinancialCubePassthroughPerShareDualFallback — 双列回退 per share
19. FinancialCubeTTMPerShareDualFallbackFactor   — TTM per share 双列回退
20. FinancialIncomeCubeTTMAbsFactor             — TTM with abs values
```

## 后续清理

| 项 | 优先级 | 说明 |
|---|--------|------|
| 清旧 batch helper | P2 | `financials.py` 中 10 个 `_batch_*` 函数；`style_quality.py` 中 19 个 `_batch_*` 函数 |
| 因子名冲突 | P2 | `current_ratio` 注册于 3 个文件，`account_receivable_turnover_days` 注册于 2 个文件 |
| guosheng 5 个保留因子 | P3 | 需要新增 base class 或等数据源完善后迁入 |
| barra.py | — | 保留现有实现（横截面回归模型） |

## 验证

```bash
pytest -v -m "not slow"            # 快速测试
python3 -m ruff check analysis_v2/factors/  # 代码检查
```
