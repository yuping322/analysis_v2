# 数值稳定性与精度审计报告

**审计日期**: 2026-05-23
**审计范围**: 技术指标模块 (indicators/indicators.py)
**测试用例数**: 25

## 执行摘要

| 类别 | 数量 |
|------|------|
| 总测试数 | 25 |
| 通过 | 21 |
| 失败 | 4 |
| Critical 级别 | 3 |
| High 级别 | 1 |

**总体评级**: ⚠️ 发现 4 个问题需关注

---

## 审计因子列表

### 核心因子（涉及除法/标准差/对数）

| 因子 | 数值敏感性 | 测试状态 |
|------|-----------|----------|
| `volatility` | 标准差, 年化 | ✅ |
| `rsi` | 除法, 比率 | ✅ |
| `atr` | 除零, TR计算 | ✅ |
| `mfi` | 除零, HL差值 | ✅ |
| `sortino_ratio` | 下行风险, 除法 | ❌ |
| `var_95` | 分位数, 除零 | ✅ |
| `garman_klass_volatility` | 对数, 除法 | ❌ |
| `parkinson_volatility` | 对数, 平方根 | ✅ |
| `variance` | 标准差 | ✅ |

---

## 详细测试结果

### 失败测试详情

#### ❌ `sortino_ratio.no_downside`
- **场景**: All positive returns
- **严重程度**: HIGH
- **问题**: Output contains unexpected inf
- **输出**: 0     0.0
1     0.0
2     0.0
3     0.0
4     0.0
5     0.0
6     0.0
7     0.0
8     0.0
9     0.0
10    0.0
11    0.0
12    0.0
13    0.0
14    0.0
15    0.0
16    0.0
17    0.0
18    0.0
19    0.0
...
- **建议**: Check Sortino when no downside

#### ❌ `garman_klass_volatility.open_eq_close`
- **场景**: No O-C difference
- **严重程度**: CRITICAL
- **问题**: Exception: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'
- **输出**: EXCEPTION: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'...
- **建议**: Check log(close/open)=0 case

#### ❌ `garman_klass_volatility.high_eq_low`
- **场景**: Zero range
- **严重程度**: CRITICAL
- **问题**: Exception: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'
- **输出**: EXCEPTION: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'...
- **建议**: Check log(HL)=0 handling

#### ❌ `garman_klass_volatility.overflow_ohlc`
- **场景**: Extreme values
- **严重程度**: CRITICAL
- **问题**: Exception: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'
- **输出**: EXCEPTION: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'...
- **建议**: Check log of large numbers


---

## 数值问题汇总

- **[HIGH]** `sortino_ratio.no_downside`: Output contains unexpected inf
- **[CRITICAL]** `garman_klass_volatility.open_eq_close`: Exception: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'
- **[CRITICAL]** `garman_klass_volatility.high_eq_low`: Exception: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'
- **[CRITICAL]** `garman_klass_volatility.overflow_ohlc`: Exception: TypeError: garman_klass_volatility() got an unexpected keyword argument 'open'

---

## 验证方法

```bash
cd /sessions/blissful-compassionate-mayer/mnt/analysis_v2
python numerical_stability_audit.py
```

---

*报告生成时间: 2026-05-23 02:08:40*
