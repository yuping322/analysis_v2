# ETF → Stock Beta+Alpha 轮动策略研究

## 目录

- [概述](#概述)
- [探索历程](#探索历程)
- [最终架构](#最终架构)
- [结果对比](#结果对比)
- [文件清单](#文件清单)
- [复现方法](#复现方法)
- [后续方向](#后续方向)

---

## 概述

**目标**: 构建 A 股 Beta+Alpha 两层策略，先通过 ETF 轮动捕捉板块动量，再在选中板块内选股获取超额收益。

```
Beta 层 (ETF轮动) ──→ 选出强势板块/行业
        │
        ▼
Bridge (ETF→行业映射) ──→ 确定选股范围
        │
        ▼
Alpha 层 (个股选择) ──→ 在行业内选 Top-5 个股
```

---

## 探索历程

### v1: 纯指数轮动（被放弃）

| 项目 | 值 |
|------|-----|
| 标的 | 7 只宽基指数（HS300, ZZ500, 创业板等） |
| 参数 | 扫描 2304 组合 |
| 最佳进攻 | 15.3%/yr, DD -48%, Sharpe 0.58 |

**结论**: 纯指数波动大、Sharpe 低，不够实用。

---

### v2: 扩展至 27 只真实 ETF

下载真实 ETF 数据（Tushare），排除科创板新股 ETF，保留从 2020 年起有数据的品种。

---

### v3: ETF 参数扫描（27 只核心池）

扫描 576 参数组合，双目标优化（进攻/稳健），使用 `risk_adjusted_momentum` 因子。

| 版本 | 参数 | AnnRet | Sharpe | MaxDD | Calmar |
|------|------|--------|--------|-------|--------|
| **进攻** | [20], vol_penalty, top-3, ME | **26.78%** | 0.73 | -44.00% | 0.60 |
| **稳健** | [5,20], vol_penalty, top-2, W-FRI, timing | 24.14% | 0.72 | **-29.67%** | 0.81 |

**CP 思考**: 趋势跟踪+动量惩罚在 ETF 上效果显著，但高回撤依然是痛点。怀疑扩 ETF 池子能改善。

---

### v3.5: 扩展 ETF 池（48 只 → 效果更差）

加入 AI、机器人、游戏、中药、云计算、大数据、旅游等主题 ETF。

| 版本 | AnnRet | Sharpe | MaxDD |
|------|--------|--------|-------|
| 进攻 (48 池) | 16.33% | 0.54 | -52.67% |
| 稳健 (48 池) | 15.13% | 0.59 | -25.73% |

**结论**: 新主题 ETF 数据太短（多数 2025 年才上市），拉低了整体表现。跨境 ETF 与 A 股日期不齐也引入噪音。

---

### v4: 动态池 + 风控（无改善）

设计两阶段扫描：
1. 基础参数 288 组合（无风控）
2. 风控扫描 9 组合（vol_target, max_dd_cut）

| 版本 | 池 | AnnRet | Sharpe | MaxDD | Calmar |
|------|-----|--------|--------|-------|--------|
| 进攻 | 核心 | 19.11% | 0.64 | -44.65% | 0.43 |
| 稳健 | 核心 | 21.31% | 0.63 | -29.67% | 0.72 |

**结论**: 风控参数（波动率目标仓位、最大回撤减仓）在最优结果中全部为 None —— 简单动量 + 定期再平衡反而更好。

---

### Beta+Alpha: ETF 轮动 → 板块 → 选股（本方案）

**核心思路**: ETF 选板块不对应任何具体股票 -> 通过映射 ETF 名称到申万一级行业 -> 在选中行业内用 alpha 因子选股。

**选股池**: 沪深 300 成分股（约 300 只）

| 指标 | v3 进攻 (纯 ETF) | Beta+Alpha | 改进 |
|------|-------------------|------------|------|
| AnnRet | 26.78% | **28.59%** | +1.8% |
| Sharpe | 0.73 | **0.97** | +33% |
| MaxDD | -44.00% | **-28.61%** | -15pp |
| Calmar | 0.60 | **1.00** | +67% |
| IR | 0.64 | **0.99** | +54% |
| MonthlyWin | 51% | **62%** | +11pp |

**性能**: 整次回测运行 ~170s（DuckDB 数据加载 ~3s，动量计算 ~165s，回测 ~2s）

---

## 最终架构

### 数据流

```
data_cache/market_data/daily/
├── etf_hist/**/*.parquet    ── DuckDB 1.5s ──→ etf_close (1474天 × 27 ETF)
└── stock_daily/**/*.parquet ── DuckDB 3s   ──→ stock_close (1449天 × 300 HS300)

data_cache/temp/
└── hs300_industry.parquet   ── Tushare ──→ industry_map (symbol → sw_l1 行业)
```

### 因子

```
risk_adjusted_momentum(close):
  1. log(close) 对时间做 OLS 回归，得到斜率 (年化收益率)
  2. R² = 趋势解释度
  3. score = 年化收益率 × R²

动量得分 = risk_adjusted_momentum(window=20) 的截面百分位排名
波动率惩罚 = 20 日波动率的截面百分位排名
最终得分 = 0.7 × 动量得分 + 0.3 × 波动率惩罚得分
```

### 调仓逻辑（每月末）

```
ETF 选择:
  在 27 只 ETF 中按得分排序 → 选 Top-3 → 等权分配

行业映射:
  每只 ETF → ETF_TO_INDUSTRY dict → 申万一级行业

个股选择:
  在映射到的行业中，取所属 HS300 股票
  按个股得分排序 → 每个行业选 Top-5 → 行业权重平分给个股
```

### ETF → 行业映射表

| ETF | 名称 | 映射行业 |
|-----|------|----------|
| 512010.SH | 医药ETF | 医药生物 |
| 512170.SH | 医疗ETF | 医药生物 |
| 512690.SH | 酒ETF | 食品饮料 |
| 512760.SH | 芯片ETF | 电子 |
| 512480.SH | 半导体ETF | 电子 |
| 512880.SH | 证券ETF | 非银金融 |
| 512800.SH | 银行ETF | 银行 |
| 512200.SH | 房地产ETF | 房地产 |
| 159928.SZ | 消费ETF | 商贸零售 |
| 515700.SH | 新能源车ETF | 汽车 |
| 515030.SH | 新能源车2 | 汽车 |
| 515050.SH | 通信ETF | 通信 |
| 159980.SZ | 有色ETF | 有色金属 |

---

## 结果对比

### 核心指标

```
                 v3 进攻    v3 稳健    v4 进攻    v4 稳健    Beta+Alpha
                ───────   ───────   ───────   ───────   ──────────
AnnRet          26.78%    24.14%    19.11%    21.31%    28.59%
Sharpe          0.73      0.72      0.64      0.63      0.97
MaxDD          -44.00%   -29.67%   -44.65%   -29.67%   -28.61%
Calmar          0.60      0.81      0.43      0.72      1.00
IR              0.64      0.51      0.77      0.70      0.99
MonthlyWin      51%       41%       55%       58%       62%
```

### 最优参数

| 参数 | v3 进攻 | v3 稳健 | Beta+Alpha |
|------|---------|---------|------------|
| 窗口 | [20] | [5,20] | [20] |
| Top-N (ETF) | 3 | 2 | 3 |
| Top-N (个股) | — | — | 5/行业 |
| 再平衡 | 月度 | 周度 | 月度 |
| Vol Penalty | 是 | 是 | 是 |
| 趋势过滤 | 否 | 否 | 否 |
| 择时 | 否 | 是 | 否 |
| 股票池 | — | — | HS300 |

---

## 文件清单

```
research/etf_to_stock_beta_alpha/
├── README.md                        ← 本文件
├── scripts/
│   ├── etf_rotation_research.py     ← v3: 27 ETF 参数扫描 + 进攻/稳健双版本
│   ├── etf_rotation_research_v4.py  ← v4: 动态池 + 风控两阶段扫描
│   ├── etf_to_stock_beta_alpha.py   ← 最终 Beta+Alpha 策略
│   └── download_target_etfs.py      ← ETF 数据批量下载（Tushare）
├── results/
│   ├── result_aggressive.json       ← v3 进攻最优结果
│   ├── result_defensive.json        ← v3 稳健最优结果
│   ├── param_scan_v3.csv            ← v3 完整参数扫描（576 组合）
│   ├── nav_aggressive.parquet       ← v3 进攻净值序列
│   ├── nav_defensive.parquet        ← v3 稳健净值序列
│   ├── v3_nav_comparison.png        ← v3 进攻vs稳健vs基准对比图
│   ├── v4_result_aggressive.json    ← v4 进攻最优
│   ├── v4_result_defensive.json     ← v4 稳健最优
│   ├── v4_nav_comparison.png        ← v4 对比图
│   ├── result.json                  ← Beta+Alpha 最终结果
│   ├── nav.parquet                  ← Beta+Alpha 净值序列
│   └── beta_alpha_nav.png           ← Beta+Alpha 净值图
└── data/
    └── hs300_industry.parquet       ← HS300 成分股行业分类缓存（Tushare）
```

---

## 复现方法

### 前置条件

```bash
# 1. 项目根目录下
source .venv/bin/activate

# 2. 确保 .env 中有 Tushare Token
echo "ANALYSIS_TUSHARE_TOKEN=你的token" > .env

# 3. 数据已同步（ETF 历史 + 个股日线 + 行业分类）
analysis-v2 data sync daily       # 或已运行过
```

### 运行步骤

```bash
# 步骤 1: 缓存 HS300 行业分类（首次运行）
python -c "
import pandas as pd
from analysis_v2.core.symbols import get_stock_pool
from analysis_v2.data.tushare_adapter import TushareDataSource
syms = get_stock_pool('HS300', date='2026-07-03')
ds = TushareDataSource()
ind_df = ds.get_industry_classification(syms)
ind_df.to_parquet('data_cache/temp/hs300_industry.parquet')
print(f'Saved {len(ind_df)} industry labels')
"

# 步骤 2: 运行 Beta+Alpha 策略
python scripts/debug/etf_to_stock_beta_alpha.py
```

> **性能**: 全程约 170s（DuckDB 数据加载 3s + 动量计算 165s + 回测 2s）
> 180s 后输出保存在 `output/etf_to_stock_beta_alpha/`

### 参数修改

在 `scripts/debug/etf_to_stock_beta_alpha.py` 头部修改：

```python
ALPHA_TOP_N = 5        # 每个行业选几只股票
BETA_TOP_N = 3         # ETF 选几只
ALPHA_WINDOWS = [20]   # 动量窗口
ALPHA_VOL_PENALTY = True  # 波动率惩罚
REBALANCE_FREQ = "ME"  # 再平衡频率 ("ME"=月, "W-FRI"=周)
STOCK_POOL = "HS300"   # 选股池
```

---

## 后续方向

1. **更优 Alpha 因子** — 当前仅用单窗口动量，可替换为多因子复合（如 alpha101_001 + 质量 + 低波）
2. **全 A 股选股** — 从 HS300 扩展到全市场（需要更快的行业分类获取方式）
3. **周度再平衡** — 目前月度，周度可能更充分地捕捉轮动机会
4. **动态个股数量** — 根据行业 ETF 置信度分配不同的个股数量
5. **独立验证集** — 2020-2023 训练 / 2024-2026 测试
6. **风控优化** — 虽然简单风控参数未改善，但 RSRS 择时或波动率自适应仓位可能有效
7. **ETF 行业映射完善** — 宽基 ETF 可退化为全市场动量选股，跨境 ETF 可映射到对应市场
