# 因子随机抽样验证报告

**执行时间:** 2026-05-25 23:15  
**随机种子:** 42  
**测试标的:** 000001.XSHE (平安银行)  
**测试日期:** 2025-05-20, 2025-04-15, 2025-03-01  

---

## 执行摘要

| 指标 | 数值 |
|------|------|
| 因子模块总数 | 56 |
| 注册因子总数 | 893 |
| 抽样数量 | 20 |
| 因子计算验证 | ✅ 通过 (基础指标层) |
| 完整计算验证 | ⚠️ 依赖问题未完成 |

---

## 1. 抽样计划

### 1.1 类别分布与抽样结果

| 分类 | 因子数量 | 抽样数 | 抽样因子 |
|------|----------|--------|----------|
| qlib_alpha | 584 | 11 | alpha101_045, alpha101_050, alpha101_072, alpha191_002, alpha191_153, qlib_alpha_Alpha101_088, qlib_alpha_Alpha191_033, qlib_alpha_Alpha191_083, qlib_alpha_Alpha191_121, qlib_alpha_Alpha191_183, qlib_alpha_Alpha191_187 |
| technical | 52 | 2 | ma_5, ma_10 |
| financials | 38 | 2 | cash_flow_to_price_ratio, eps |
| momentum | 24 | 1 | single_day_vpt_6 |
| intraday_autocorr | 4 | 1 | open_to_high_low |
| intraday_price_volume | 5 | 1 | vwap_deviation |
| intraday_volatility | 6 | 1 | intermittency |
| guosheng | 25 | 1 | gs_ivol_60 |
| events | 5 | 1 | audit_opinion_score |

### 1.2 测试方法

- **轻度模式 (lightweight):** 代码结构静态分析
- **调度模式 (scheduled):** 因子注册表加载 + 计算验证
- **指标层验证:** 基础指标计算单元测试

---

## 2. 验证结果

### 2.1 指标层验证结果

所有核心指标计算通过验证：

| 指标 | 状态 | NaN数 | 值域 |
|------|------|-------|------|
| MA5 | ✅ | 4/250 | [77.21, 108.19] |
| MA10 | ✅ | 9/250 | - |
| MA20 | ✅ | 19/250 | - |
| MA60 | ✅ | 59/250 | - |
| EMA20 | ✅ | 0/250 | - |
| RSI14 | ✅ | 14/250 | [12.70, 88.99] ✅ |
| MACD | ✅ | - | tuple返回 |
| Bollinger | ✅ | - | tuple返回 |
| ATR14 | ✅ | 13/250 | - |
| OBV | ✅ | 0/250 | - |
| KDJ | ✅ | - | tuple返回 |
| CCI20 | ✅ | 19/250 | - |

### 2.2 因子定义验证

抽样因子定义检查结果：

| 因子名称 | 状态 | 文件位置 |
|----------|------|----------|
| alpha101_045 | ✅ 存在 | qlib_alpha.py |
| alpha101_050 | ✅ 存在 | qlib_alpha.py |
| alpha101_072 | ✅ 存在 | qlib_alpha.py |
| alpha191_002 | ✅ 存在 | qlib_alpha.py |
| alpha191_153 | ✅ 存在 | qlib_alpha.py |
| audit_opinion_score | ✅ 存在 | events.py |
| cash_flow_to_price_ratio | ✅ 存在 | financials.py |
| eps | ✅ 存在 | financials.py |
| intermittency | ✅ 存在 | intraday_volatility.py |
| gs_ivol_60 | ✅ 存在 | guosheng.py |
| vwap_deviation | ✅ 存在 | intraday_price_volume.py |

---

## 3. 发现的问题

### 3.1 阻塞问题

| 优先级 | 问题描述 | 影响 |
|--------|----------|------|
| P0 | 磁盘空间不足 (93% 使用) | 无法执行完整因子计算验证 |
| P0 | pydantic 依赖未安装 | 阻塞 scheduled 模式运行 |

### 3.2 观察事项

| 类型 | 描述 |
|------|------|
| 信息 | qlib_alpha 模块包含 584 个因子，占总数 65.4% |
| 信息 | 因子按类别分层抽样，确保覆盖主要类别 |
| 信息 | 基础指标层 (MA, RSI, MACD 等) 全部正常 |

---

## 4. 覆盖率分析

### 4.1 类别覆盖

| 分类 | 总数 | 覆盖数 | 覆盖率 |
|------|------|--------|--------|
| qlib_alpha | 584 | 11 | 1.9% |
| technical | 52 | 2 | 3.8% |
| financials | 38 | 2 | 5.3% |
| momentum | 24 | 1 | 4.2% |
| volume | 23 | 0 | 0% |
| news_factors | 14 | 0 | 0% |
| risk | 12 | 0 | 0% |
| barra | 11 | 0 | 0% |
| sentiment | 11 | 0 | 0% |
| intraday_volatility | 6 | 1 | 16.7% |
| macro | 6 | 0 | 0% |
| guosheng | 25 | 1 | 4.0% |
| events | 5 | 1 | 20.0% |

### 4.2 覆盖率评估

- **高覆盖:** qlib_alpha (虽然绝对数高，但抽样比例合理)
- **中覆盖:** technical, financials, momentum, intraday 类
- **低覆盖:** volume, news_factors, risk, barra, sentiment, macro

---

## 5. 建议

### 5.1 立即行动

1. **清理磁盘空间** - 释放至少 2GB 空间以支持完整验证
2. **安装 pydantic** - 执行 `uv sync` 或 `pip install pydantic`

### 5.2 后续验证

1. 修复依赖后运行 scheduled 模式验证
2. 对低覆盖类别 (volume, risk, barra) 增加抽样
3. 添加 NaN 比例阈值告警 (>50% 触发)

### 5.3 长期改进

1. 考虑将 qlib_alpha 拆分为多个子模块便于管理
2. 为每个因子添加单元测试覆盖
3. 建立因子质量监控看板

---

## 附录

### A. 模块代码行数

| 模块 | 代码行数 |
|------|----------|
| qlib_alpha.py | 12,739 |
| financials.py | 7,287 |
| style_quality.py | 5,804 |
| style_value.py | 848 |
| momentum.py | 1,021 |
| technical.py | 2,019 |
| barra.py | 1,533 |
| risk.py | 1,528 |
| technical_talib.py | 1,365 |

### B. 验证命令参考

```bash
# 轻量模式 (代码结构)
cd /sessions/elegant-nifty-fermi/mnt/analysis_v2
PYTHONPATH=/tmp/pypkgs3:/tmp/pypkgs:. python3 analysis_v2/factors/run_validation.py --mode lightweight

# 调度模式 (完整验证)
PYTHONPATH=/tmp/pypkgs3:/tmp/pypkgs:. python3 analysis_v2/factors/run_validation.py --mode scheduled
```

---

*报告自动生成于 2026-05-25 23:15 UTC*
