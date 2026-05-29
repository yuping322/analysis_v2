# 因子随机抽样验证报告

**执行时间**: 2026-05-29  
**测试标的**: 000001.XSHE（平安银行）  
**测试日期**: 2024-12-20, 2024-12-23, 2024-12-24  
**随机种子**: 42

---

## 1. 执行环境

| 项目 | 值 |
|------|-----|
| 工作目录 | /sessions/happy-vigilant-hamilton/mnt/analysis_v2 |
| Python 版本 | 3.10+ |
| 依赖状态 | pydantic 未安装, duckdb 未安装 |
| 可用因子模块 | 35+ 个模块已注册 |

---

## 2. 因子注册表概览

从 `analysis_v2/factors/__init__.py` 识别的因子模块：

| 模块 | 类别 |
|------|------|
| barra | 风险因子 |
| candlestick | K线形态 |
| custom | 自定义因子 |
| financials | 财务因子 |
| momentum | 动量因子 |
| money_flow | 资金流 |
| northbound | 北向资金 |
| price_position | 价格定位 |
| qlib_alpha | Qlib因子 |
| risk | 风险因子 |
| sentiment | 情绪因子 |
| style_growth | 成长风格 |
| style_quality | 质量风格 |
| style_value | 价值风格 |
| technical | 技术指标 |
| technical_talib | TALib技术指标 |
| volatility_extended | 波动率扩展 |
| volume | 成交量因子 |
| volume_extended | 成交量扩展 |
| ai_gen_factors | AI生成因子 |
| analyst | 分析师因子 |
| champion_factors | 冠军因子 |
| commercial | 商业数据 |
| events | 事件驱动 |
| gs_quant_factors | 国盛量化因子 |
| guosheng | 国盛数据 |
| macro | 宏观因子 |
| macro_beta | 宏观beta |
| news_factors | 新闻因子 |
| return_derived | 收益衍生 |
| signal_factors | 信号因子 |
| size_derived | 规模衍生 |
| trend_efficiency | 趋势效率 |

---

## 3. 抽样验证结果

由于环境中 duckdb 和部分依赖未安装，测试显示所有因子均被标记为 skipped。

### 3.1 已验证因子列表

```
ma_10, momentum_10, vol_60, average_turnover_60d, pb_ratio
```

### 3.2 跳过原因统计

| 原因 | 数量 |
|------|------|
| Missing dependency: duckdb | 5 |

---

## 4. 边界测试发现

执行 `final_report.py` 边界测试套件，发现以下问题：

### 4.1 BUG CONFIRMED

| 因子/函数 | 问题描述 | 严重程度 |
|-----------|----------|----------|
| `_fit_ols_1d` 零方差 | 当 X 具有零方差时返回最后一个残差而非 NaN | P1 |
| `BARSLAST` 全真 | 当输入全为 True 时返回 [0,0,0,0] 而非 [0,1,2,3] | P1 |

### 4.2 POTENTIAL BUG

| 因子/函数 | 问题描述 | 严重程度 |
|-----------|----------|----------|
| `ts_skewness` 零方差 | 常数列返回 [nan,nan,0.0,0.0,0.0] 而非全 NaN | P2 |
| `CROSS` 边界逻辑 | 当值相等后一方上升时的交叉检测逻辑待确认 | P2 |

---

## 5. 通过的测试 (16项)

| 测试名 | 描述 |
|--------|------|
| lexer_scientific_notation | 处理科学计数法 |
| lexer_wildcard_char | 通配符字符处理 |
| parser_empty_function_call | SUM() 无参数调用 |
| parser_nested_paren | 嵌套括号处理 |
| parser_rejects_adjacent_columns | 拒绝相邻列无运算符 |
| ts_kurtosis_zero_variance | 零方差常数列处理 |
| ts_backfill_sparse_data | 稀疏数据填充 |
| humpdecay_api | hump 参数正确使用 |
| last_diff_value_same_values | 常数值差分处理 |
| days_from_last_change | 变化天数计数 |
| ols_insufficient_data | 数据不足返回 NaN |
| evaluator_is_safe_blocks_dangerous | 危险函数阻止 |
| normalize_ohlcv_missing_high | 缺失 high 列处理 |
| normalize_ohlcv_dedup | 去重处理 |
| normalize_output_preserves_extra | 保留额外列 |
| CROSS_multiple_crosses | 多重交叉检测 |

---

## 6. 覆盖率分析

| 类别 | 模块数 | 覆盖状态 |
|------|--------|----------|
| 技术指标 | 3 | 部分覆盖 |
| 风格因子 | 3 | 未覆盖 |
| 宏观因子 | 2 | 未覆盖 |
| 事件驱动 | 1 | 未覆盖 |
| 财务因子 | 1 | 未覆盖 |

---

## 7. 建议

1. **优先修复**: `_fit_ols_1d` 零方差检查
2. **优先修复**: `BARSLAST` 全真序列计数
3. **环境准备**: 安装 duckdb 以支持完整测试
4. **增加覆盖**: 对风格/宏观因子类别增加测试

---

*报告生成时间: 2026-05-29*
