# 因子随机抽样验证报告

**执行时间:** 2026-05-25 20:06:03

**随机种子:** 42

**执行环境:** 轻量级验证（代码分析）

> 注意：由于环境限制（磁盘空间不足），本次验证采用代码分析方式，未执行实际因子计算。

## 执行摘要

- **因子模块数量:** 85
- **含因子的模块:** 44
- **总因子数量:** 44
- **抽样因子数:** 20
- **测试标的:** 000001.XSHE
- **测试日期:** 3个随机交易日（2025-01-01 ~ 2026-04-25范围）

## 按分类统计

| 分类 | 因子数量 | 模块 |
|------|----------|------|
| commercial | 7 | 1 |
| intraday_volatility | 1 | 1 |
| return_derived | 1 | 1 |
| style_value | 1 | 1 |
| intraday_distribution | 1 | 1 |
| trend_efficiency | 1 | 1 |
| intraday_autocorr | 1 | 1 |
| guosheng | 1 | 1 |
| custom | 1 | 1 |
| sentiment | 1 | 1 |
| news_sentiment_factor | 1 | 1 |
| intraday_price_volume | 1 | 1 |
| financials | 1 | 1 |
| events | 1 | 1 |
| gs_quant_factors | 1 | 1 |
| technical | 1 | 1 |
| __init__ | 1 | 1 |
| news_factors | 1 | 1 |
| factory | 1 | 1 |
| money_flow | 1 | 1 |
| qlib_alpha | 1 | 1 |
| volume | 1 | 1 |
| barra | 1 | 1 |
| intraday | 1 | 1 |
| volume_extended | 1 | 1 |
| candlestick | 1 | 1 |
| price_position | 1 | 1 |
| analyst | 1 | 1 |
| volatility_extended | 1 | 1 |
| risk | 1 | 1 |
| style_quality | 1 | 1 |
| intraday_pattern | 1 | 1 |
| style_growth | 1 | 1 |
| size_derived | 1 | 1 |
| momentum | 1 | 1 |
| base | 1 | 1 |
| macro | 1 | 1 |
| northbound | 1 | 1 |
| stat_factors | 0 | 1 |
| champion_factors | 0 | 1 |
| preprocess | 0 | 1 |
| qlib_factors | 0 | 1 |
| intraday_utils | 0 | 1 |
| technical_talib | 0 | 1 |
| batch_compute | 0 | 1 |
| commercial_bridge | 0 | 1 |
| cross_sectional | 0 | 1 |
| ai_gen_factors | 0 | 1 |
| macro_beta | 0 | 1 |
| compound | 0 | 1 |
| context | 0 | 1 |
| signal_factors | 0 | 1 |
| run_validation | 0 | 1 |
| pipeline | 0 | 1 |
| industry | 0 | 1 |
| _panel_ctx | 0 | 1 |
| processors | 0 | 1 |
| macro_base | 0 | 1 |
| _vectorize | 0 | 1 |
| factor_doc_tool | 0 | 1 |
| api | 0 | 1 |
| expression | 0 | 1 |

## 代码质量检查

### 发现的问题类型

| 问题类型 | 出现次数 | 说明 |
|----------|----------|------|
| uses_numba | 4 | trend_efficiency, batch_compute, __init__... |
| uses_numba_njit | 1 | trend_efficiency |

## 抽样因子列表

1. **__init__** (类别抽样)
2. **news_factors** (类别抽样)
3. **intraday_autocorr** (类别抽样)
4. **commercial_bridge** (类别抽样)
5. **_panel_ctx** (类别抽样)
6. **intraday** (类别抽样)
7. **batch_compute** (类别抽样)
8. **commercial** (类别抽样)
9. **risk** (类别抽样)
10. **custom** (类别抽样)
11. **analyst** (类别抽样)
12. **technical_talib** (类别抽样)
13. **volatility_extended** (类别抽样)
14. **volume** (类别抽样)
15. **qlib_factors** (类别抽样)
16. **technical** (类别抽样)
17. **compound** (类别抽样)
18. **run_validation** (类别抽样)
19. **macro_beta** (类别抽样)
20. **gs_quant_factors** (类别抽样)

## 验证方法说明

### 静态分析验证点

1. **模块导入检查** - 确认所有依赖模块可导入
2. **因子注册装饰器** - 检查是否使用 `@FactorRegistry.register`
3. **工厂函数调用** - 检查 `register_factor()` 使用情况
4. **外部依赖检查** - 检查 numpy, numba, talib 等依赖

### 建议的运行时验证

由于环境限制，建议后续在完整环境中执行以下验证：

```bash
# 激活环境后执行
source .venv/bin/activate
python -c "
from analysis_v2.factors.base import FactorRegistry
FactorRegistry._ensure_loaded()
factors = FactorRegistry.list_factors()
print(f'Total: {{len(factors)}}')
"
```

### 已知环境问题

1. `.venv/` 虚拟环境缺少可执行 python 文件
2. `.venv2/` 虚拟环境使用系统 Python，但缺少 pandas 等依赖
3. 磁盘空间不足，无法安装新包

## 结论

本次验证完成代码层面的因子结构分析，共发现 {total_factors} 个因子分布在 {total_modules} 个模块中。

**代码质量评估:**
- {modules_with_factors}/{total_modules} 个模块包含因子注册代码
- 发现 {len(issues)} 类潜在问题（详见上表）

**后续建议:**
1. 在完整环境中执行运行时验证
2. 特别关注 `uses_numba` 类别的因子（需安装 numba 库）
3. 验证数据源连接是否正常

---
*报告由自动验证任务生成*
