# 因子随机抽样验证报告

**生成时间**: 2026-05-11-0236
**测试标的**: 000001.XSHE
**测试日期**: 2024-01-15, 2024-02-15, 2024-03-15
**随机种子**: 42
**总因子数**: 593
**抽样数量**: 36

---

## 1. 抽样计划

| 类别 | 抽样数 |
|------|--------|
| analyst | 1 |
| barra | 1 |
| base | 1 |
| candlestick | 1 |
| custom | 1 |
| events | 1 |
| financials | 2 |
| intraday | 1 |
| intraday_autocorr | 1 |
| intraday_distribution | 1 |
| intraday_pattern | 1 |
| intraday_price_volume | 1 |
| intraday_volatility | 1 |
| macro | 1 |
| momentum | 2 |
| money_flow | 1 |
| news_sentiment_factor | 1 |
| northbound | 1 |
| price_position | 1 |
| qlib_alpha | 3 |
| return_derived | 1 |
| risk | 1 |
| sentiment | 1 |
| style_quality | 1 |
| style_value | 1 |
| technical | 2 |
| trend_efficiency | 1 |
| volatility_extended | 1 |
| volume | 2 |
| volume_extended | 1 |


---

## 2. 执行环境

**工作树目录**: /tmp/wt-numerical-audit-20260511-0203
**Python**: 系统默认 (pandas 2.3.3, numpy 2.2.6)

**关键依赖状态**:
- duckdb: **未安装** ← 这是阻塞性问题
- pandas: 2.3.3 ✓
- numpy: 2.2.6 ✓

**导入失败链条**:
```
factors/__init__.py (line 40)
  └── from . import barra, financials, technical, ...
      └── factors/barra.py (line 25)
          └── from ..core.utils import safe_divide
              └── core/__init__.py (line 26)
                  └── from ..data.abstract_data_source ...
                      └── data/__init__.py (line 101)
                          └── from .storage import ...
                              └── data/storage.py (line 19)
                                  └── from ..core.store import StoreManager
                                      └── core/store/__init__.py (line 3)
                                          └── from .duckdb import DuckDBEngine
                                              └── core/store/duckdb.py (line 13)
                                                  └── import duckdb  ← ModuleNotFoundError
```

**影响**: 所有因子模块 (`factors/*`) 均无法导入，因为 `data/storage.py` 在包级别导入时就会加载 `DuckDBEngine`，进而触发 `import duckdb`。

**解决方案**: 在执行验证前，需安装 duckdb：
```bash
pip install duckdb --break-system-packages
```

---

## 3. 验证结果统计

| 指标 | 数量 |
|------|------|
| 总测试数 | 108 |
| 通过 (pass) | 0 |
| 警告 (warning) | 0 |
| 错误 (error) | 0 |
| 崩溃 (crash) | 108 |
| 跳过 (skip) | 0 |

**优先级分布**:
- P0 (崩溃/未捕获异常): **108** — 全为 duckdb 导入失败
- P1 (数值错误/类型错误): 0
- P2 (边界条件/高NaN/时间不对齐): 0

**通过率**: 0.0%（所有测试因环境问题无法执行）

---

## 4. 发现的问题

### P0 - 环境依赖缺失：duckdb 未安装

**严重程度**: P0（阻塞所有因子计算）

**影响范围**: 所有 593 个注册因子（本次抽样 36 个 × 3 个测试日期 = 108 个测试）

**根因**: `data/storage.py` 在包级别导入 `DuckDBEngine`，而 DuckDBEngine 的初始化需要 `import duckdb`。即使不实际使用数据库存储，导入因子模块链时也会触发此依赖。

**修复建议**:
1. 方案A（推荐）: 安装 duckdb: `pip install duckdb --break-system-packages`
2. 方案B: 将 `data/storage.py` 中的 `DuckDBEngine` 导入改为延迟导入（lazy import），使 factors 模块可以在无 duckdb 环境下加载
3. 方案C: 在 factors 模块的 `__init__.py` 中捕获 `ModuleNotFoundError`，实现可选依赖的优雅降级

**复现步骤**:
```python
cd /tmp/wt-numerical-audit-20260511-0203
python3 -c "from analysis_v2.factors import FactorRegistry"
# ModuleNotFoundError: No module named 'duckdb'
```

---

## 5. 详细验证结果

| 因子 | 类别 | 状态 | 原因 | 严重度 |
|------|------|------|------|--------|
| alpha101_058 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha101_058 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha101_058 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha101_013 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha101_013 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha101_013 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha191_040 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha191_040 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| alpha191_040 | qlib_alpha | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| net_invest_cash_flow_ttm | financials | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| net_invest_cash_flow_ttm | financials | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| net_invest_cash_flow_ttm | financials | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| long_term_predicted_earnings_growth | financials | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| long_term_predicted_earnings_growth | financials | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| long_term_predicted_earnings_growth | financials | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| ema_20 | technical | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| ema_20 | technical | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| ema_20 | technical | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| bias_24 | technical | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| bias_24 | technical | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| bias_24 | technical | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| rank_1m | momentum | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| rank_1m | momentum | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| rank_1m | momentum | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| volume_1m | momentum | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| volume_1m | momentum | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| volume_1m | momentum | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vosc | volume | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vosc | volume | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vosc | volume | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vol_20 | volume | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vol_20 | volume | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vol_20 | volume | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vdiff | sentiment | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vdiff | sentiment | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| vdiff | sentiment | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| sharpe_ratio_20 | risk | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| sharpe_ratio_20 | risk | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| sharpe_ratio_20 | risk | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| beta | barra | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| beta | barra | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| beta | barra | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| realized_volatility | intraday | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| realized_volatility | intraday | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| realized_volatility | intraday | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| upper_shadow_ratio | candlestick | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| upper_shadow_ratio | candlestick | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| upper_shadow_ratio | candlestick | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| force_index | money_flow | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| force_index | money_flow | crash | ModuleNotFoundError: No module named 'duckdb' — 导入... | P0 |
| ... | ... | ... | ... | ... |
| (共 108 条记录) | | | | |


---

## 6. 覆盖率分析

总注册因子: **593**
本次抽样: **36** 个，覆盖率 **6.1%**

| 类别 | 注册数 | 抽样数 | 覆盖率 |
|------|--------|--------|--------|
| analyst | 2 | 1 | 50% |
| barra | 6 | 1 | 17% |
| base | 2 | 1 | 50% |
| candlestick | 6 | 1 | 17% |
| custom | 5 | 1 | 20% |
| events | 2 | 1 | 50% |
| financials | 64 | 2 | 3% |
| intraday | 2 | 1 | 50% |
| intraday_autocorr | 6 | 1 | 17% |
| intraday_distribution | 4 | 1 | 25% |
| intraday_pattern | 4 | 1 | 25% |
| intraday_price_volume | 6 | 1 | 17% |
| intraday_volatility | 6 | 1 | 17% |
| macro | 1 | 1 | 100% |
| momentum | 24 | 2 | 8% |
| money_flow | 6 | 1 | 17% |
| news_sentiment_factor | 2 | 1 | 50% |
| northbound | 4 | 1 | 25% |
| price_position | 6 | 1 | 17% |
| qlib_alpha | 292 | 3 | 1% |
| return_derived | 7 | 1 | 14% |
| risk | 12 | 1 | 8% |
| sentiment | 16 | 1 | 6% |
| style_quality | 3 | 1 | 33% |
| style_value | 11 | 1 | 9% |
| technical | 57 | 2 | 4% |
| trend_efficiency | 3 | 1 | 33% |
| volatility_extended | 9 | 1 | 11% |
| volume | 23 | 2 | 9% |
| volume_extended | 2 | 1 | 50% |


---

## 7. 下一步行动

1. **立即**: 安装 duckdb (`pip install duckdb --break-system-packages`)
2. **重新运行**: 因子随机抽样验证任务
3. **长期**: 考虑将 duckdb 设为可选依赖，实现 factors 模块的优雅降级

---

*报告由 Cowork 因子随机抽样验证任务自动生成*
