# Composite Factor 实盘化方案
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> **目的**: 将 `composite_factor_mining_report.md` 产出的 `ens_equal` 策略
> 从实验脚本转化为可日频运行的生产信号。
>
> **前提**: 充分复用 `analysis_v2/ml/v3/` 已有 217 个文件的能力, 最小化新建代码。
>
> **日期**: 2026-07-01
>
> **关联文档**:
> - 策略来源: `composite_factor_mining_report.md` (实验报告)
> - 终态设计: `live-trading-design.md` (未实现的整体设计, 1540 行)
> - 本文档范围: **composite factor → v3 ML 选股信号** 的中间桥梁

---

## 1. 问题陈述

`composite_factor_mining_report.md` 产出 4 个 composite 因子 (`mf_rev` /
`aplus_emac_gate` / `champ_trend` / `pure_mf_gate`) 与一个集成策略
`ens_equal` (4 composite 等权 rank 集成, OOS IC=0.126, IR=0.845)。

但**全部配方硬编码在 `scripts/mine_composite_r3.py` 脚本里**, 既不能被
`factor_batch` 自动计算, 也不能被 v3/v4 ML 训练管线直接消费。

本文档回答: **如何用 ~150 行代码, 让 `ens_equal` 接入 v3 训练管线,
产出日频选股信号?**

---

## 2. 复用资产盘点 (已确认存在)

### 2.1 因子侧 (Layer 1)

| 已有 | 文件 | 作用 |
|------|------|------|
| `CompoundExpressionFactor` | `analysis_v2/factors/compound.py:307` | **核心**: 支持引用其他注册因子的复合表达式因子, 安全 eval |
| `emac_120` / `emac_60` | `analysis_v2/factors/technical.py:1892` 等 | 已注册为 FactorBase 子类, factor_batch 直接算 |
| `bbic` | `analysis_v2/factors/momentum.py` | 已注册 |
| `amount` / `volume` | 原始 OHLCV 列 | 无需注册, 表达式中直接引用 |
| `single_day_vpt_12` / `force_index_ma` | `analysis_v2/factors/money_flow.py` | 已注册 |
| 4 个 champion 因子 | `analysis_v2/factors/champion_factors.py:42` `sync_champions_to_factors()` | 自动从 `data_cache/champions/champions_registry.json` 注册为 `CompoundExpressionFactor` |
| `factor_batch` 计算管线 | `analysis_v2/factor_batch/cli.py` | 每日算所有注册因子, 写入 `data_cache/factors/{date}/factors.parquet` |
| `FactorRegistry` | `analysis_v2/factors/base.py` | 集中管理所有注册因子, 启动时通过 import 自动发现 |

**结论**: 6 个 base factor + 4 个 champion 因子**已全部可被 factor_batch 计算**。

### 2.2 桥接侧 (Layer 1→2)

| 已有 | 文件 | 作用 |
|------|------|------|
| `bridge.export_factors_to_csv()` | `analysis_v2/ml/bridge.py:22` | FactorAPI → v3 训练用的 CSV 格式 (`data_cache/ml_data/factors/{year}/factors_{date}.csv`) |
| `load_factor_panel()` | `analysis_v2/ml/v3/common/data_utils.py:29` | v3 加载训练数据的统一入口, 按 `factor_cols` 列表读列 |
| `bridge_quality` | `analysis_v2/ml/bridge_quality.py` | 因子质量门 (QualityGate) 筛选 |
| `bridge_backtest` | `analysis_v2/ml/bridge_backtest.py` | v3 回测结果 → bootstrap CI / VaR / 交易分析 |

**结论**: 因子 → v3 训练数据 的桥接**已完整**, 只需传入 factor 名字符串。

### 2.3 v3 训练 + 实盘 (Layer 2)

| 已有 | 文件 | 作用 |
|------|------|------|
| v3 训练 | `analysis_v2/ml/v3/ml/train_daily_model.py` | LightGBM/XGBoost/Ridge, 接受 `--feature-cols` |
| v3 Walk-Forward | `analysis_v2/ml/v3/ml/model_training.py` | 时序滚动验证 |
| v3 规则系统 | `analysis_v2/ml/v3/rules/` (5 个文件) | `tradability_rules`, `risk_guard_rules`, `constraint_rules`, `rule_diagnostics`, `rule_registry` |
| v3 信号构建 | `analysis_v2/ml/v3/signals/` | `signal_builder`, `signal_filter` |
| v3 组合构建 | `analysis_v2/ml/v3/portfolio/` (4 个文件) | `optimizer`, `position_manager`, `rebalance`, `risk_model_proxy` |
| v3 回测引擎 | `analysis_v2/ml/v3/backtest/engine_daily.py` | 日频回测, 含 transaction_cost + corporate_action |
| v3 滚动回测 | `analysis_v2/ml/v3/pipelines/rolling_backtest.py` | 多周期滚动验证 |
| **v3 live predictor** | `analysis_v2/ml/v3/live/predictor.py:564` | **核心**: 加载最新模型 + 当日因子 + 硬规则过滤 + ML 打分 + TopK 选股 + 写 CSV |

**结论**: v3 已有**完整的生产管线**, 唯独缺"输入的特征列定义"。

### 2.4 v4 联合 (Layer 2, 可选增强)

| 已有 | 文件 | 作用 |
|------|------|------|
| `CombinedStrategy` | `analysis_v2/ml/v4/strategy.py:72` | v2 周 + v3 天 双阈值共识选股 |

**结论**: v4 已能包装 v3, **本方案默认不接入 v4, 简化链路**。

---

## 3. 总架构

```
┌──────────────────────────────────────────────────────────────────────┐
│                  每个交易日 15:30 收盘后 (1 次)                       │
└──────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
        ┌────────────────────────────────────────────────────┐
        │ Step 1: factor_batch 计算 5 个 composite            │
        │  $ analysis-v2 factor compute run                   │
        │  内部: 6 base factor + 4 champion → 4 composite     │
        │       → ens_equal                                    │
        │  写入: data_cache/factors/{YYYY-MM-DD}/factors.parquet│
        └────────────────────────────────────────────────────┘
                                  │
                                  ▼
        ┌────────────────────────────────────────────────────┐
        │ Step 2: 导出 v3 训练数据 (CSV)                       │
        │  $ analysis-v2 factor ml-bridge                     │
        │      --factor-list mf_rev,aplus_emac_gate,           │
        │                 champ_trend,pure_mf_gate,ens_equal  │
        │  写入: data_cache/ml_data/factors/{YYYY}/            │
        │        factors_{YYYYMMDD}.csv                       │
        └────────────────────────────────────────────────────┘
                                  │
                                  ▼
        ┌────────────────────────────────────────────────────┐
        │ Step 3: v3 模型训练 (一次性, 不必每日)               │
        │  $ python -m analysis_v2.ml.v3.ml.train_daily_model  │
        │      --feature-cols mf_rev,...                      │
        │  输出: output/v3/models/model_*.pkl                  │
        │  指标: Walk-Forward CV IC mean / IC IR             │
        └────────────────────────────────────────────────────┘
                                  │
                                  ▼
        ┌────────────────────────────────────────────────────┐
        │ Step 4: v3 live predictor (每日)                     │
        │  $ python -m analysis_v2.ml.v3.live.predictor        │
        │      --top_k 30                                      │
        │  内部: 加载最新模型 + 当日因子 CSV                   │
        │       + 硬规则过滤 (ST/停牌/无成交)                  │
        │       + 截面 rank 标准化                            │
        │       + ML 打分 + TopK 选股                          │
        │  输出: output/v3/live/ml_top30_{YYYYMMDD}.csv        │
        └────────────────────────────────────────────────────┘
                                  │
                                  ▼
                          选股结果已就绪
                          (含 instrument, ml_score, score_rank)
```

---

## 4. 实施步骤

### Step 1: 新建 composite 因子注册文件 (1 个文件, ~80 行)

**新建** `analysis_v2/factors/composite_strategy.py`:

```python
"""Composite strategy factors — 4 composite + ens_equal.

实现来自 docs/composite_factor_mining_report.md:
  - 4 个 composite (mf_rev, aplus_emac_gate, champ_trend, pure_mf_gate)
  - ens_equal = 4 composite 等权 rank 集成

通过 FactorRegistry.register() 注册后, factor_batch 会自动计算
并存入 data_cache/factors/{date}/factors.parquet。
"""
from __future__ import annotations

from .base import FactorRegistry
from .compound import CompoundExpressionFactor

# 4 个 champion 因子在 data_cache/champions/champions_registry.json
# 已通过 champion_factors.py::sync_champions_to_factors() 注册。
# 表达式中直接引用即可 (CompoundExpressionFactor 自动解析依赖)。

# ── 1. mf_rev: 资金流反转 ──
# 报告 IC=0.108, IR=0.718, MONO=0.75
# 逻辑: 做空交易活跃股(资金流出), 做多低流动性大市值(冠军因子)
FactorRegistry.register(CompoundExpressionFactor(
    name="mf_rev",
    expression=(
        "-0.35*rank(amount) - 0.25*rank(volume) "
        "- 0.15*rank(single_day_vpt_12) "
        "- 0.15*rank(force_index_ma) "
        "+0.10*rank(champion_gen_1)"
    ),
    category="composite_strategy",
    detail="资金流反转 composite (IC=0.108, IR=0.718)",
))

# ── 2. aplus_emac_gate: A+ 趋势门控 ──
# 报告 IC=0.090, IR=0.586
# 逻辑: 只在 emac_120 > 0 (上升趋势) 时启用量价因子
# _gate 语义: 把 champion 乘以 (emac_120 > 0) 的 0/1 掩码
FactorRegistry.register(CompoundExpressionFactor(
    name="aplus_emac_gate",
    expression=(
        # gate: emac_120 > 0 时启用 champion
        "(emac_120 > 0) * (0.25*rank(champion_gen_1) "
        "+ 0.18*rank(champion_gen_7) "
        "+ 0.18*rank(champion_gen_8)) "
        # 无门控部分
        "+ 0.15*rank(emac_120) + 0.12*rank(bbic) "
        "- 0.07*rank(amount) - 0.05*rank(volume)"
    ),
    category="composite_strategy",
    detail="A+ 趋势门控 (IC=0.090, IR=0.586)",
))

# ── 3. champ_trend: 冠军+趋势 ──
# 报告 IC=0.093, IR=0.587
# 逻辑: 趋势 + 低流动性 + 反拥挤
FactorRegistry.register(CompoundExpressionFactor(
    name="champ_trend",
    expression=(
        "0.20*rank(champion_gen_1) + 0.15*rank(champion_gen_10) "
        "+ 0.20*rank(emac_120) + 0.15*rank(bbic) "
        "- 0.15*rank(amount) - 0.10*rank(volume) "
        "- 0.05*rank(force_index_ma)"
    ),
    category="composite_strategy",
    detail="冠军趋势 (IC=0.093, IR=0.587)",
))

# ── 4. pure_mf_gate: 纯资金流门控 ──
# 报告 IC=0.107, IR=0.714
# 逻辑: bbic > 0 (价格中轨以上) 时启用 champion
FactorRegistry.register(CompoundExpressionFactor(
    name="pure_mf_gate",
    expression=(
        # gate: bbic > 0 时启用 champion
        "(bbic > 0) * 0.15*rank(champion_gen_1) "
        # 反向做空高换手
        "- 0.30*rank(amount) - 0.25*rank(volume) "
        "- 0.15*rank(single_day_vpt_12) "
        "- 0.15*rank(force_index_ma)"
    ),
    category="composite_strategy",
    detail="纯资金流门控 (IC=0.107, IR=0.714)",
))

# ── 5. ens_equal: 集成策略 ──
# 报告 OOS IC=0.126, IR=0.845
# 4 composite 等权 rank 集成
FactorRegistry.register(CompoundExpressionFactor(
    name="ens_equal",
    expression=(
        "rank(mf_rev) + rank(aplus_emac_gate) "
        "+ rank(champ_trend) + rank(pure_mf_gate)"
    ),
    category="composite_strategy",
    detail="4 composite 等权 rank 集成 (OOS IC=0.126, IR=0.845)",
))
```

**关键设计**:
- 复用 `CompoundExpressionFactor`: 自动解析 `rank()`, `champion_gen_1` 等依赖
- 用 `rank()` 替代 z-score: 与报告 Round 2 起的方法一致
- 用 `(emac_120 > 0) * f(...)` 实现 gate 语义: 等价于原脚本的 `p[gate <= 0] = 0.0`
- 不需要写新类: 不重复造 FactorBase

### Step 2: 单日冒烟测试 (验证实值)

```bash
# 1. 验证注册成功
analysis-v2 factor list --category composite_strategy
# 预期输出: mf_rev, aplus_emac_gate, champ_trend, pure_mf_gate, ens_equal

# 2. 确保 champion 因子已同步
analysis-v2 research champions-sync

# 3. 算一天试一下
analysis-v2 factor compute run --start 2024-01-24 --end 2024-01-25

# 4. 看 parquet 里是否有 ens_equal 列
python -c "
import pyarrow.parquet as pq
df = pq.read_table('data_cache/factors/2024/2024-01-25/factors.parquet').to_pandas()
targets = ['mf_rev','aplus_emac_gate','champ_trend','pure_mf_gate','ens_equal',
          'champion_gen_1','emac_120','bbic']
print('Columns present:', [c for c in targets if c in df.columns])
print('Missing:', [c for c in targets if c not in df.columns])
for c in targets:
    if c in df.columns:
        n = df[c].notna().sum()
        print(f'  {c}: non-null={n}, sample={df[c].dropna().head(2).tolist()}')
"
```

**预期输出**:
```
Columns present: ['mf_rev', 'aplus_emac_gate', 'champ_trend',
                  'pure_mf_gate', 'ens_equal', 'champion_gen_1',
                  'emac_120', 'bbic']
Missing: []
  mf_rev: non-null=823, sample=[0.42, -0.31]
  ens_equal: non-null=823, sample=[1.85, 0.92]
  ...
```

**如果失败**:
- 列缺失 → `analysis-v2 research champions-sync` 同步
- NaN 比例高 → 检查 base factor 是否在该日有数据

### Step 3: 2 年数据 IC 验证

```bash
# 1. 算 2 年全量
analysis-v2 factor compute run --start 2024-01-01 --end 2026-06-30

# 2. 评估 ens_equal 的 IC/IR
analysis-v2 factor eval ic --factor ens_equal --start 2024-01-01 --end 2026-06-30
analysis-v2 factor eval ic --factor mf_rev --start 2024-01-01 --end 2026-06-30
analysis-v2 factor eval ic --factor aplus_emac_gate --start 2024-01-01 --end 2026-06-30
analysis-v2 factor eval ic --factor champ_trend --start 2024-01-01 --end 2026-06-30
analysis-v2 factor eval ic --factor pure_mf_gate --start 2024-01-01 --end 2026-06-30
```

**决策点**:
| ens_equal IC | 行动 |
|-------------|------|
| ≥ 0.05, IR ≥ 0.4 | 进入 Step 4 (集成 v3) |
| 0.02 ~ 0.05 | 用纯量价版本 (去掉 champion 依赖, 改 expression 即可) |
| < 0.02 | 重新跑 GA 挖掘 champion, 走 Phase 0 反馈 |

### Step 4: 接入 v3 训练

```bash
# 1. 导出 v3 训练数据
analysis-v2 factor ml-bridge \
  --factor-list mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate,ens_equal,emac_120,bbic

# 2. 训练 v3 模型 (单次, 隔周重新训练即可)
python -m analysis_v2.ml.v3.ml.train_daily_model \
  --feature-cols mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate,ens_equal \
  --train-end 2026-04-30

# 3. 滚动回测 (验证 OOS 稳定性)
python -m analysis_v2.ml.v3.pipelines.rolling_backtest \
  --feature-cols mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate,ens_equal \
  --start 2025-01-01 --end 2026-06-30
```

**v3 训练自动完成**:
- 加载 CSV → 截面 rank 标准化 → 缺失值处理
- QualityGate 因子筛选 → 剔除低 IC 因子
- Walk-Forward CV (5 折, 时序滚动)
- 全量训练 → 保存 pkl
- 输出 CV IC mean / IR / 命中报告

**v3 训练报告**:
- 模型文件: `output/v3/models/model_gbm_*.pkl`
- 摘要: `output/v3/models/model_gbm_*.json` (含 cv_results, mean_ic, factor_cols)
- 训练日志: `logs/v3/`

### Step 5: v3 live 选股 (每日)

```bash
# 1. 选股
python -m analysis_v2.ml.v3.live.predictor --top_k 30

# 2. 输出: output/v3/live/ml_top30_20260701.csv
#    列: rank, instrument, ml_score, score_pct,
#        circulating_market_cap_亿, price_no_fq, eps_ttm, roe_ttm
```

**v3 live predictor 自动完成**:
- `load_latest_model()`: 找 `model_*.pkl` 中 train_end 最新的
- `load_today_factors()`: 找 `data_cache/ml_data/factors/{YYYY}/factors_{YYYYMMDD}.csv` 最新的
- `apply_hard_rules()`: 用 `ml/v3/rules/rule_registry.py::apply_all_rules()` 过滤 ST/停牌/无成交
- `score_today()`: 截面 rank 标准化 + 模型预测 + score_rank / score_pct
- `select_top_k()`: 选 ml_score 最高的 30 支
- `save_output()`: 写 CSV

### Step 6: v3 daily backtest 完整验证 (含交易成本)

```bash
# 完整日频回测 (含 transaction_cost.py + corporate_action.py + T+1)
python -m analysis_v2.ml.v3.pipelines.run_backtest_daily \
  --feature-cols mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate \
  --start 2025-01-01 --end 2026-06-30

# 高级分析 (bootstrap CI / VaR / 交易分析)
python -c "
from analysis_v2.ml.bridge_backtest import compute_advanced_analytics
import pandas as pd
perf = pd.read_parquet('output/v3/backtest/performance.parquet')
analytics = compute_advanced_analytics(perf, verbose=True)
"
```

**v3 引擎已处理**:
- 交易成本 (8 bps 默认, 可在 `DailyConfig` 调整)
- 企业行为 (分红送转, 停复牌)
- 调仓频率 (每日)
- 最小持有期 (3 天)
- 换手上限 (20% 日双边)
- 单股权重上限 (5%)
- T+1 限制

### Step 7: 日频调度 (1 个 shell 脚本, ~30 行)

**新建** `scripts/daily_signal.sh`:

```bash
#!/bin/bash
# 日频选股管道 — composite factor + v3 ML
# 用法: bash scripts/daily_signal.sh [YYYY-MM-DD]
set -euo pipefail

DATE=${1:-$(date +%Y-%m-%d)}
DATE_NO_DASH=$(echo $DATE | tr -d '-')
LOG_DIR="logs/daily_signal"
mkdir -p $LOG_DIR

echo "[$(date)] === Composite Factor Daily Pipeline ===" | tee -a $LOG_DIR/$DATE_NO_DASH.log

# 1. 算所有因子 (含 5 个 composite)
echo "[$(date)] Step 1: factor compute" | tee -a $LOG_DIR/$DATE_NO_DASH.log
analysis-v2 factor compute run --end-date $DATE 2>&1 | tee -a $LOG_DIR/$DATE_NO_DASH.log

# 2. 导出 v3 CSV
echo "[$(date)] Step 2: ml-bridge export" | tee -a $LOG_DIR/$DATE_NO_DASH.log
analysis-v2 factor ml-bridge --factor-list \
  mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate,ens_equal,emac_120,bbic \
  2>&1 | tee -a $LOG_DIR/$DATE_NO_DASH.log

# 3. v3 live 选股
echo "[$(date)] Step 3: v3 live predictor" | tee -a $LOG_DIR/$DATE_NO_DASH.log
python -m analysis_v2.ml.v3.live.predictor --top_k 30 \
  2>&1 | tee -a $LOG_DIR/$DATE_NO_DASH.log

# 4. 输出汇总
echo "[$(date)] Step 4: result summary" | tee -a $LOG_DIR/$DATE_NO_DASH.log
python -c "
import pandas as pd
df = pd.read_csv('output/v3/live/ml_top30_${DATE_NO_DASH}.csv')
print(f'\\n今日 ({$DATE}) 选出 {len(df)} 支股票')
print(df[['rank','instrument','ml_score','score_pct']].head(10).to_string(index=False))
" 2>&1 | tee -a $LOG_DIR/$DATE_NO_DASH.log

echo "[$(date)] === Done ===" | tee -a $LOG_DIR/$DATE_NO_DASH.log
```

**挂 crontab** (盘后 15:30):
```bash
30 15 * * 1-5 cd /path/to/analysis_v2 && bash scripts/daily_signal.sh >> logs/cron.log 2>&1
```

### Step 8 (可选): 接入 v4 联合策略

**修改** `analysis_v2/ml/v4/strategy.py`, 新增 30 行:

```python
def score_composite(self, date: str) -> pd.DataFrame:
    """加载 ens_equal 因子当日值 (本方案的产出)"""
    from analysis_v2.ml.v3.live.predictor import (
        find_file_by_date, load_factors,
    )
    file_path = find_file_by_date(date)
    df = load_factors(file_path)
    if "ens_equal" not in df.columns:
        raise ValueError(
            f"ens_equal factor not found in {file_path}. "
            f"Run analysis-v2 factor compute first."
        )
    df["ens_equal_rank"] = df["ens_equal"].rank(pct=True)
    return df[["instrument", "ens_equal_rank"]].rename(
        columns={"ens_equal_rank": "composite_pct"}
    )

def combine(self, v2_df, v3_df, composite_df):
    """3-way 共识: v2周 + v3天 + composite综合"""
    merged = v2_df.merge(v3_df, on="instrument").merge(
        composite_df, on="instrument"
    )
    merged["combined_score"] = merged[
        ["v2_pct_rank", "score_pct", "composite_pct"]
    ].min(axis=1)
    return merged.nlargest(self.config.top_k, "combined_score")
```

**注意**: v3 已经把 4 composite 当特征学进去了, **v4 联合可能冗余**。建议先在 v3 单一框架内验证, 确认效果后再决定是否加 v4。

---

## 5. 文件改动清单 (总计 ~150 行)

| 类型 | 文件 | 行数 | 状态 |
|------|------|------|------|
| **新建** | `analysis_v2/factors/composite_strategy.py` | ~80 | 必做 |
| **新建** | `scripts/daily_signal.sh` | ~30 | 必做 |
| **修改** | `analysis_v2/ml/v4/strategy.py` | +30 | 可选 (v4 增强) |
| v3 训练管线 | - | 0 | 已有, 不改 |
| factor_batch | - | 0 | 已有, 不改 |
| 桥接 bridge.py | - | 0 | 已有, 接受任意 factor_names |
| v3 live predictor | - | 0 | 已有 |
| 规则系统 v3/rules/ | - | 0 | 已有 |
| 组合 v3/portfolio/ | - | 0 | 已有 |
| 回测 v3/backtest/ | - | 0 | 已有 |
| champion 同步 | - | 0 | 已有 |

**v3 零改动。factor_batch 零改动。bridge.py 零改动。**

---

## 6. 时间线

| 周 | 任务 | 验证标准 |
|---|------|---------|
| W1 Day 1-2 | Step 1: 写 `composite_strategy.py` | `factor list` 查到 5 个 composite |
| W1 Day 3 | Step 2: 单日冒烟 | parquet 里有 `ens_equal` 实值 |
| W1 Day 4-5 | Step 3: 2 年 IC 验证 | `ens_equal` IC > 0.05 |
| W2 | Step 4-5: v3 训练 + 选股 | v3 模型 CV IC > 0.04 |
| W3 | Step 6: v3 daily backtest | 扣成本后 Sharpe > 1.0 |
| W4 | Step 7: 日频脚本 | 脚本能跑出今日选股 |
| W5-W12 | 模拟盘 | 8 周稳定 + IC 监控 |
| W13+ | 实盘通道 (Step 9) | 小资金实盘 |

---

## 7. 风险与决策点

### 7.1 关键风险

| 风险 | 触发条件 | 缓解 |
|------|----------|------|
| **champion 因子已衰减** | ens_equal IC < 0.05 | 改 expression, 去掉 `champion_gen_*`, 改用 `emac_120` + `bbic` + 量价 |
| **rank() 在 expression 中不支持** | expression 解析报错 | 确认 `CompoundExpressionFactor._init_ref_resolution()` 是否把 `rank` 当 GA 滚动算子; 若不支持, 改用 `zscore` |
| **base factor 名字不一致** | parquet 缺列 | `analysis-v2 factor list` 确认实际名字 (e.g. `force_index_ma` 实际可能叫 `force_index_13` 之类) |
| **gate 表达式不等价** | composite IC 与报告 ±10% | 原脚本用 `<=0.5`, 本方案用 `>0`; 需用 `analysis-v2 factor eval ic` 对比 |
| **v3 训练失败** | LightGBM 报错 | 检查 `data_cache/ml_data/factors/{YYYY}/` 目录是否有当月数据 |
| **v3 live predictor 找不到模型** | `output/v3/models/` 为空 | 先跑 Step 4 训练 |

### 7.2 决策树

```
ens_equal IC ≥ 0.05 且 IR ≥ 0.4
  │
  ├─ v3 训练 CV IC ≥ 0.04  → 模拟盘
  │
  └─ v3 训练 CV IC < 0.04  → 特征集回退:
      ├─ 去掉 champion (留量价)
      ├─ 去掉 ens_equal (只用 4 composite 各自分开喂)
      └─ 加权而非等权 (在 v3 模型里自动学)

champion 已衰减 (ens_equal IC < 0.02)
  │
  └─ 改写 composite_strategy.py:
      ├─ 去掉所有 champion 引用
      ├─ 用 emac_120, bbic, amount, volume, single_day_vpt_12, force_index_ma 6 个量价
      └─ 重新跑 Step 3
```

---

## 8. 不在本方案范围 (明确不做)

- ❌ 不重写回测引擎 — 复用 v3/backtest
- ❌ 不实现自定义组合优化 — 复用 v3/portfolio
- ❌ 不写自定义规则系统 — 复用 v3/rules
- ❌ 不实现 QMT 真实下单 — 见 `live-trading-design.md` Phase 4
- ❌ 不重新挖掘 champion — 用现有 4 个, IC 不行再说
- ❌ 不重构 v3 任何代码

---

## 9. 立即可做的第一周动作

**Day 1 (今天)**:

```bash
# 1. 创建文件
$EDITOR analysis_v2/factors/composite_strategy.py
# 复制 Step 1 中的代码

# 2. 触发自动注册 (任何 factor CLI 都会 import)
analysis-v2 factor list --category composite_strategy
# 预期: mf_rev, aplus_emac_gate, champ_trend, pure_mf_gate, ens_equal

# 3. 确认 champion 已注册
analysis-v2 research champions-sync
analysis-v2 factor list --category champion
```

**Day 2**:

```bash
# 4. 算一天
analysis-v2 factor compute run --start 2024-01-24 --end 2024-01-25

# 5. 看实值
python -c "
import pyarrow.parquet as pq
df = pq.read_table('data_cache/factors/2024/2024-01-25/factors.parquet').to_pandas()
for c in ['mf_rev','ens_equal','champion_gen_1']:
    print(f'{c}: non-null={df[c].notna().sum() if c in df.columns else \"MISSING\"}')
"
```

**Day 3-5**:

```bash
# 6. 算全量
analysis-v2 factor compute run --start 2024-01-01 --end 2026-06-30

# 7. 跑 IC 评估
analysis-v2 factor eval ic --factor ens_equal --start 2024-01-01 --end 2026-06-30
```

**预期产出**:
- `composite_strategy.py` 文件 (~80 行)
- 5 个 composite 因子在 `data_cache/factors/`
- 2 年 ens_equal IC 报告
- 决策: 走模拟盘 / 修 expression / 重挖 champion

---

## 10. 端到端示例 (从空到首日选股)

```bash
# === 一次性: 准备环境 ===
analysis-v2 research champions-sync                # 同步 4 个 champion 因子
$EDITOR analysis_v2/factors/composite_strategy.py   # 复制本文件 Step 1 代码

# === 一次性: 算全量因子 ===
analysis-v2 factor compute run --start 2024-01-01 --end 2026-06-30

# === 验证 ens_equal ===
analysis-v2 factor eval ic --factor ens_equal --start 2024-01-01 --end 2026-06-30
# 看到 IC > 0.05 继续; 否则看决策树

# === 一次性: 训练 v3 模型 ===
analysis-v2 factor ml-bridge --factor-list \
  mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate,ens_equal,emac_120,bbic

python -m analysis_v2.ml.v3.ml.train_daily_model \
  --feature-cols mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate,ens_equal \
  --train-end 2026-04-30

# === 一次性: 滚动回测 ===
python -m analysis_v2.ml.v3.pipelines.rolling_backtest \
  --feature-cols mf_rev,aplus_emac_gate,champ_trend,pure_mf_gate,ens_equal \
  --start 2025-01-01 --end 2026-06-30

# === 每日: 选股 ===
bash scripts/daily_signal.sh 2026-07-01
# 输出: output/v3/live/ml_top30_20260701.csv
```

---

## 11. 关键路径依赖图

```
composite_strategy.py  ──→  factor_batch 计算  ──→  parquet
                                                       │
                                                       ▼
                                          factor ml-bridge (export)
                                                       │
                                                       ▼
                                            data_cache/ml_data/factors/
                                                       │
                                                       ▼
                            v3 train_daily_model  ──→  model_*.pkl
                            v3 rolling_backtest  ──→  performance report
                            v3 live.predictor    ──→  top30 CSV  (每日)
```

**关键路径只有 4 步**, 全部在已有模块内。

---

## 12. 后续扩展 (Phase 5+)

完成 Step 1-7 后, 模拟盘运行 1-3 个月, 然后:

- **Phase 6**: 实盘通道 — 复用 `live-trading-design.md` 的 PaperExchange
  + QMTAdapter (`analysis_v2/live_trading/` 新建, ~600 行)
- **Phase 7**: 持续维护 — 监控 champion 因子 IC, 触发 retrain

但这些是 `live-trading-design.md` 已有完整设计的内容, 不在本文档范围。

---

**总结**: 本方案将 `composite_factor_mining_report.md` 产出的 `ens_equal` 策略
**用 ~80 行 composite 因子注册代码 + 现有 v3 管线**, 转化为可日频运行的选股信号。
**v3 零改动, factor_batch 零改动, bridge.py 零改动。**
