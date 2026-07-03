# 标准化市场评估框架

**版本**: v1 (2026-07-03)
**模块**: `analysis_v2/evaluation/statistics/market_assessment/`
**核心引擎**: `analysis_v2/evaluation/reporting/market_assessment/`

---

## 1. 设计目标

将市场评估从"临时分析脚本"升级为**标准化、可重复、多层粒度**的框架：

- **4D** → 顶层四大板块风格判断（决策最快）
- **8D** → 中粒度财务面扩展（机构视角）
- **15D** → 细粒度因子覆盖（量化研究）
- **18D** → 全量注册维度（含空因子预留位）

---

## 2. 四层维度架构

### 2.1 预设层级

```
PRESET_4D (4 维度)
├── Defense  — 好公司 + 便宜 + 低波 + 分红
├── Alpha    — 价格动量 + 机构 + 分析师 + 聪明钱
├── SMB      — 小盘暴露
└── Theme    — 情绪 + 资金 + K线 + 连板

PRESET_8D (8 维度)
├── 4D 全部
├── CashFlow  — 现金流 (因子待接入)
├── Leverage  — 杠杆 (因子待接入)
├── Efficiency — 效率 (因子待接入)
└── Liquidity  — 流动性 (因子待接入)

PRESET_15D (有因子维度)
├── 8D 中的有因子维度
├── VolumePrice     — 量价关系
├── VolatilityRisk  — 波动风险
├── Pattern         — 模式识别
├── Dividend        — 分红
├── Sector          — 行业轮动
└── Flow            — 资金流

PRESET_18D (全量注册, 含空因子)
├── PRESET_15D 全部
├── Trend       — 趋势 (待接入)
├── Growth      — 增长 (待接入)
├── Macro       — 宏观 (待接入)
└── Analyst     — 分析师预期 (待接入)
```

### 2.2 维度说明

| 维度 | 分类 | 因子数 | 说明 |
|------|------|:------:|------|
| Defense | 防御底仓 | 10 | Value + 低波 + 分红+质量 |
| Alpha | 进攻 Alpha | 7 | 价格动量 + 趋势 |
| SMB | 小盘暴露 | 3 | 市值因子 (倒序) |
| Theme | 短线题材 | 14 | 情绪+资金+K线 |
| VolumePrice | 量价关系 | 2 | 收盘/开盘比, 高低比 |
| VolatilityRisk | 波动风险 | 3 | 波动率 + VaR + 最大回撤 (倒序) |
| Pattern | 模式识别 | 3 | 实体比 + 影线比 + 收盘位置 |
| Dividend | 分红 | 1 | 股息率 |
| Sector | 行业轮动 | 30 | 行业哑变量 |
| Flow | 资金流 | 6 | CMF + ForceIndex + 量比等 |
| CashFlow | 现金流 | 0 | (待接入因子) |
| Leverage | 杠杆 | 0 | (待接入因子) |
| Efficiency | 效率 | 0 | (待接入因子) |
| Liquidity | 流动性 | 0 | (待接入因子) |
| Trend | 趋势 | 0 | (待接入因子) |
| Growth | 增长 | 0 | (待接入因子) |
| Macro | 宏观 | 0 | (待接入因子) |
| Analyst | 分析师预期 | 0 | (待接入因子) |

---

## 3. 流水线 Pipeline

```
┌─────────────────────────────────────────────────────────┐
│  Step 1: 因子可用性检查                                   │
│  summarize_availability(dims, start, end)                │
│  → {dim: {matched, wanted, missing_factors}}             │
├─────────────────────────────────────────────────────────┤
│  Step 2: 加载因子面板                                    │
│  load_dimensions(dims, start, end)                       │
│  → {dim: {factor_name: DataFrame(date × symbol)}}        │
│  + load_daily_returns(start, end)                        │
│  → DataFrame(date × symbol) of change_pct                │
├─────────────────────────────────────────────────────────┤
│  Step 2.5: 前向填充                                      │
│  forward_fill_factor_panels(dim_factors, ret_dates)      │
│  → 对齐因子日期到收益率日期, gap guard=5d                │
├─────────────────────────────────────────────────────────┤
│  Step 3: 维度日收益 (Long-Short Portfolio Return)        │
│  compute_dim_daily_alpha(dim_factors, ret_panel)         │
│  算法:                                                   │
│    1. 每日按因子值排序→top10%做多, bottom10%做空         │
│    2. 下一交易日多空组合收益率均值差                      │
│    3. 等权聚合到维度                                     │
│  → DataFrame(date × dim) [单位: %/d]                    │
├─────────────────────────────────────────────────────────┤
│  Step 4: 显著性检验                                      │
│  compute_significance(dim_alpha)                         │
│  → t-test + FDR BH + 滚动窗口显著性                     │
│  → {dim: {mean_pct, t, p, fdr_sig, nom_sig}}           │
├─────────────────────────────────────────────────────────┤
│  Step 4b: 市场状态分析                                    │
│  market_state: {state, summary, dims_state}             │
│  包括: 百分位、趋势方向、综合状态判断                     │
├─────────────────────────────────────────────────────────┤
│  Step 5: 输出                                            │
│  report.md + result.json + manifest.json                │
│  + dim_daily_alpha.csv + significance_summary.csv        │
└─────────────────────────────────────────────────────────┘
```

---

## 4. 核心算法：Long-Short Portfolio Return

与旧版 z-score 价差的关键区别：

| 方面 | 旧版 (z-score) | 新版 (real return) |
|------|---------------|-------------------|
| 度量单位 | σ (标准差) | %/d (实际收益率) |
| 经济含义 | 截面离散度 | 多空组合实际盈亏 |
| 跨期可比 | 是 (标准化后) | 是 (收益率) |
| 跨维度可比 | 近似 | 精确 |
| 实现 | _compute_factor_return() | compute_factor_long_short_return() |

算法步骤：
1. 每天按因子值排序
2. 前 10% → 做多，后 10% → 做空
3. 下一交易日：多组合均值 − 空组合均值 = 因子日收益
4. 维度的所有因子等权聚合 → 维度日收益

---

## 5. 使用方式

### CLI

```bash
# 4D 核心维度 (默认)
analysis-v2 market

# 18D 全量维度
analysis-v2 market --preset 18d

# active 自动检测
analysis-v2 market --preset active

# 自定义区间
analysis-v2 market --start 2026-06-01 --end 2026-07-01 --preset 8d

# 列出预设
analysis-v2 market --presets

# 静默模式
analysis-v2 market --quiet
```

### Python API

```python
from analysis_v2.evaluation.statistics.market_assessment import (
    assess, assess_4d, assess_full,
    list_presets, get_results, print_summary,
)

# 一键运行
result = assess(preset="4d", start_date="2026-05-01", end_date="2026-07-01")

# 阅读评估结果
sig = result["significance"]  # {dim: {mean_pct, t, p, fdr_sig}}
avail = result["availability"]  # {dim: {matched, wanted, missing}}

# 打印摘要
print(print_summary(result))

# 获取最近结果
latest = get_results()
```

---

## 6. 数据质量注意事项

1. **因子日期稀疏**：当前因子缓存约 111 天/年，May-Jun 约 30 天
2. **平板日期检测**：自动移除因子值重复的日期（如 2026-05-07→05-29）
3. **全零日期检测**：自动移除因子值全零的日期（如 2026-05-19）
4. **前向填充 gap guard**：最多前填充 5 个交易日
5. **STATISTICAL POWER**：40 天数据不足以达到 FDR 显著
   - 建议至少 120 天交易日（~6 个月）做完整验证
   - 40 天可用于趋势判断但不可用于统计推断

---

## 7. 限制与待办

- [ ] CashFlow/Leverage/Efficiency/Liquidity/Trend/Growth/Macro/Analyst 因子待接入
- [ ] 行业轮动因子 (Sector) 当前为 30 个行业哑变量，非收益率维度
- [ ] 因子缓存加载慢（~90s 首次加载），考虑 Parquet 分区优化
- [ ] 支持高频（周/月）滚动窗口验证
- [ ] 当前 forward-fill 仅正向，需考虑 backward-fill 用于实盘模拟
