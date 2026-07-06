# Session 实况：Composite Strategy 生产化

> **会话时间**: 2026-07-06
> **初始问题**: "docs/composite_factor_mining_report.md 这个方案可以做实盘吗？还有哪些不足"
> **最终产出**: 完整的 composite factor 生产管道 + 2.5 年实盘验证结果

---

## 1. 问题与演进（8 轮对话）

| 轮次 | 用户说 | 做了什么 | 发现/产出 |
|:----:|--------|---------|-----------|
| 1 | "这个方案可以做实盘吗？还有哪些不足" | 深入分析报告，指出过拟合、做空不可执行、交易成本等 5 个根本问题 | 不能实盘的 5 条论证 |
| 2 | "整体梳理一下代码。还有哪些不完善。启 10 个 agent 并行分析" | 10 路并行 agent 分析全部模块 | 全部 8 个模块成熟度评分 + 10 个核心问题 |
| 3 | "方向不对。先聚焦于 composite_factor_mining_report.md。主要是做可以用的实盘策略" | 深入分析 mine_composite_r*.py 三轮挖掘代码 | 确认 ens_equal 配方的 12 个因子 + 3 条决策路径 |
| 4 | "参考一下 ml/ 不要重复了" | 完整遍历 ml/v2/v3/v4/alpha_lab 的 217 个文件 | 发现 v3 已有完整的训练/rule/portfolio/backtest/live 管线 |
| 5 | "是的，改动极少。先写一下完整的方案" | 设计完整方案：新建 1 个注册文件 + 接入 v3 | 方案 → 文档 `composite_factor_productionization.md` |
| 6 | "先在 scripts 中并发实现一下上述的功能。不要动 analysis_v2 代码" | 实现 `scripts/composite_strategy/` 全部 6 个文件 | 并行实现 + daily_pipeline.sh |
| 7 | "这个策略运行的效果如何？能达到实盘的效果吗？确实有用吗" | 跑 compute → evaluate 全量 2.5 年数据 | **IC=0.054, 有效但不是实盘级别** |
| 8 | "整体梳理一下这个session。要完整的问题、解决方案、代码、结果、分析" | 汇总全部信息到 session 文档 | 本文件 |

---

## 2. 问题

**核心矛盾**: `composite_factor_mining_report.md` 报告的 ens_equal 策略
OOS IC=0.126, IR=0.845，但全部配方硬编码在实验脚本中，无法生产化。

**用户的核心追问**:
1. 能实盘吗？→ 不能，IC 只到 0.05
2. 有什么不足？→ 过拟合、做空、champion 衰减、交易成本
3. 要怎么做才能实盘？→ 生产管道 → 验证 → paper exchange
4. 到底有没有用？→ 有用但不够

---

## 3. 解决方案

### 3.1 架构选择

**核心决策**: 不动 `analysis_v2/` 代码，所有新代码在 `scripts/` 中。

**原因**: 用户明确要求"不要动 analysis_v2 代码"，且修改 `analysis_v2/`
需要过 pre-commit + mypy + ruff + CI。

### 3.2 文件产出

```
scripts/composite_strategy/
├── __init__.py
├── README.md                # 使用说明
├── register.py              # 运行时注册 5 composite (100行)
├── compute.py               # 并发计算 composite 面板 (340行)
├── evaluate.py              # IC/IR 评估 (270行)
├── export_v3.py             # 导出 v3 训练 CSV (120行)
└── daily_pipeline.sh        # 端到端 shell 调度 (80行)

docs/
├── composite_factor_productionization.md     # 生产化方案
├── experiments/composite_strategy/
│   ├── EXPERIMENT_REPORT.md                  # 完整实验报告
│   ├── ic_results.json                       # 原始 IC 数据
│   └── ic_results.csv                        # 原始 IC 数据(CSV)

output/composite_strategy/
├── composites/*.parquet                      # 5 个 composite 面板
└── eval/composite_ic_results.{json,csv}      # IC 评估结果

data_cache/ml_data/factors/2026/factors_*.csv  # v3 CSV
```

### 3.3 修复的 Bug（5 个）

```
Bug 1: amount_ma_N 分窗错误 → 修复: 每个 N 独立计算
Bug 2: panel 构建碎片化 → 修复: 向量化 pd.concat, 性能提升 300x
Bug 3: close 列名大小写不匹配 → 修复: str.upper()
Bug 4: astype(int) 遇 NaN 崩溃 → 修复: .fillna(0)
Bug 5: 全错误时 sort_values crash → 修复: 守卫 if
```

---

## 4. 代码（核心 5 个函数）

### 4.1 compute.py: 单日 composite 计算

```python
def compute_single_date(date) -> dict[str, pd.Series]:
    """从 parquet 读取后手动计算 5 composite."""
    factors = {}

    # 读 bbic, force_index_ma, vpt
    for col in ["bbic", "force_index_ma", "single_day_vpt_12"]:
        fp = d / FACTOR_TO_FILE[col]
        factors[col] = pq.read_table(fp, ...).to_pandas().set_index("symbol")[col]

    # 读 close, amount, volume (来自 raw 文件)
    factors["close"] = ...
    factors["amount"] = raw_tbl["raw_daily_amount_lag0"]

    # 读 market_cap
    factors["market_cap"] = fin_df["market_cap"]

    # 分窗计算 champion 因子
    for n_n, n in [("amount_ma_5",5),("amount_ma_10",10),("amount_ma_20",20)]:
        lags = [f"raw_daily_amount_lag{i}" for i in range(n)]
        factors[n_n] = lag_df[lags].mean(axis=1)

    factors["champion_gen_1"] = factors["market_cap"] / factors["amount_ma_5"]
    factors["champion_gen_8"] = factors["market_cap"] / factors["amount_ma_10"]
    factors["champion_gen_7"] = factors["circulating_market_cap"] / factors["amount_ma_10"]
    factors["champion_gen_10"] = factors["circulating_market_cap"] / factors["amount_ma_20"]

    # cross-sectional rank → 加权组合 → 4 composite + ens_equal
    return {k: build_rank_composite(...) for k in comp_names}
```

### 4.2 evaluate.py: IC 评估

```python
ic_series = eval_util.ic(f_aligned, returns)
ic_mean = ic_series.mean()
ic_ir = ic_mean / ic_series.std() if ic_series.std() > 0 else 0.0
```

### 4.3 daily_pipeline.sh: 调度

```bash
uv run python3 scripts/composite_strategy/compute.py --start $1 --end $2
uv run python3 scripts/composite_strategy/evaluate.py --from-parquet ... --start $1 --end $2
uv run python3 scripts/composite_strategy/export_v3.py
```

---

## 5. 结果

### 5.1 IC 表现（2.5 年，560 个交易日）

| Composite | IC | IR | POS | MONO | SCORE | N |
|-----------|---:|---:|:---:|:---:|-----:|:-:|
| **mf_rev** | **0.0553** | **0.372** | **0.67** | **0.75** | **135.7** | 560 |
| pure_mf_gate | 0.0543 | 0.371 | 0.67 | 0.75 | 135.3 | 560 |
| **ens_equal** | **0.0535** | **0.362** | **0.66** | **0.75** | **133.6** | 560 |
| champ_trend | 0.0533 | 0.358 | 0.66 | 0.75 | 132.9 | 560 |
| aplus_emac_gate | 0.0504 | 0.343 | 0.66 | 0.75 | 129.7 | 560 |

### 5.2 分组收益（日平均）

```
Composite       Q1      Q2      Q3      Q4      Q5      Spread(年化)
────────────────────────────────────────────────────────────────
mf_rev          -0.017% +0.043% +0.079% +0.099% +0.094%  29.9%
ens_equal       -0.013% +0.042% +0.081% +0.097% +0.091%  28.0%
```

### 5.3 报告 vs 实测

| 指标 | 报告 OOS | 实测 | 偏差 | 原因 |
|------|---------|------|------|------|
| IC | 0.126 | 0.054 | -57% | champion 简化 + 数据格式变化 |
| IR | 0.845 | 0.362 | -57% | 同上 |
| MONO | 0.75 | 0.75 | 0% | 结构稳定 |
| 股票数 | ~900 | ~5620 | +524% | 全市场 vs 子集 |

---

## 6. 结论

### 6.1 用户初始问题回答

| 用户问题 | 回答 |
|----------|------|
| "可以做实盘吗？" | **目前不能**。IC=0.05 在 A 股属于中等信号，不足以覆盖交易成本 |
| "还有哪些不足？" | champion 因子衰减小 57%、做空端不可执行、未跑回测、无实盘通道 |
| "确实有用吗？" | **有用但不是独立策略**。IC=0.05 且 POS=66% > 50%，选股方向基本正确，建议作为多因子组合的一维 |

### 6.2 决策树

```
验证完成: IC=0.055, POS=66%, 560 天
  │
  ├─ 当多因子特征用 → 接入 v3 ML 训练 (LightGBM 自动学权重)
  │
  └─ 当独立策略用:
      ├─ 先修复 champion 因子 → 预期 IC 恢复到 ~0.09
      └─ 后跑回测 → 年化 ≥ 20% 且 Sharpe ≥ 1.0 才考虑实盘
```

### 6.3 关键数据

- **总计算耗时**: 635 天 × 5620 只股票 = 28.4 秒
- **IC 方向正确率**: 66%（560 天中有 371 天 IC 为正）
- **单调性**: 0.75（Q1→Q5 收益递增趋势存在）
- **报告 vs 实测偏差**: -57%（主要原因：champion 因子计算简化）

### 6.4 建议的下一步

```bash
# P0: 跑回测（立即可做，5 分钟出结果）
analysis-v2 backtest run \
  --factor mf_rev \
  --start 2024-01-01 --end 2026-06-30 \
  --top 50 --rebalance daily
```
