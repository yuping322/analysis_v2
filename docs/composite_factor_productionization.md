# Composite Factor 生产化方案

> **目的**: 将 `composite_factor_mining_report.md` 产出的 `ens_equal` 策略
> 从实验脚本转化为可日频运行的生产信号。
>
> **实现回顾**: 以 `scripts/composite_strategy/` 中的并发实现完成了所有代码，
> 不动 `analysis_v2/` 任何代码。
>
> **最新状态**: 2.5 年实盘验证完成（详见 `docs/experiments/composite_strategy/EXPERIMENT_REPORT.md`）
>
> **日期**: 2026-07-06

---

## 1. 问题陈述

`composite_factor_mining_report.md` 报告了 IC=0.126, IR=0.845 的 ens_equal 策略。
但全部配方硬编码在 `scripts/mine_composite_r3.py` 脚本中，
既不能被 `factor_batch` 自动计算，也不能被 v3 ML 训练管线消费。

## 2. 解决方案

**核心**: 在 `scripts/` 中实现独立管道，不动 `analysis_v2/` 代码。

### 2.1 架构

```
data_cache/factors/{date}/*.parquet
           ↓
  scripts/composite_strategy/compute.py  (并发按日读取)
           ↓
  5 composite 面板 (date × symbol)
           ↓
  ┌──────────┴──────────┐
  ↓                     ↓
  evaluate.py          export_v3.py
  (IC/IR)              (v3 CSV)
```

### 2.2 文件结构

```
scripts/composite_strategy/
├── register.py          # 运行时注册 5 composite 到 FactorRegistry
├── compute.py           # 并发计算 composite 面板
├── evaluate.py          # IC/IR/分组收益
├── export_v3.py         # 导出 v3 CSV
└── daily_pipeline.sh    # 端到端调度
```

### 2.3 性能优化

| 优化 | 效果 |
|------|------|
| date 级 `ThreadPoolExecutor` | 142 天批量 0.4s（vs 原始逐元素构建 >2 分钟） |
| pyarrow 列级过滤 | 只读需要的列，避免全表扫描 |
| 向量化 panel 构建 | `pd.concat()` 替代逐 `(date, symbol)` 赋值 |

## 3. 实测结果（2026-07-06 验证）

### 3.1 数据范围

| 维度 | 值 |
|------|----|
| 日期 | 2024-01-01 ~ 2026-06-30 |
| 交易日 | 635（IC 有效 560） |
| 股票数 | ~5620 只/日 |
| 计算耗时 | 28.4 秒 |

### 3.2 IC 表现

| Composite | IC | IR | POS | MONO | N |
|-----------|---:|---:|:---:|:---:|:-:|
| mf_rev | **0.055** | 0.372 | 0.67 | 0.75 | 560 |
| pure_mf_gate | 0.054 | 0.371 | 0.67 | 0.75 | 560 |
| ens_equal | 0.054 | 0.362 | 0.66 | 0.75 | 560 |
| champ_trend | 0.053 | 0.358 | 0.66 | 0.75 | 560 |
| aplus_emac_gate | 0.050 | 0.343 | 0.66 | 0.75 | 560 |

### 3.3 与报告对比

| 指标 | 原报告 | 实测 | 偏差 | 原因 |
|------|--------|------|------|------|
| IC | 0.126 | 0.054 | -57% | champion 因子简化 |
| IR | 0.845 | 0.362 | -57% | 同上 |
| MONO | 0.75 | 0.75 | 0% | 结构稳定 |

## 4. 结论

**IC=0.05, POS=66%, 560 天稳定，是真实有效的选股信号，但强度不足以做独立实盘策略。**
建议用作多因子组合的一维，或接入 v3 ML 训练做后续处理。

## 5. 关联文档

| 文档 | 内容 |
|------|------|
| `scripts/composite_strategy/README.md` | 代码使用说明 |
| `docs/experiments/composite_strategy/EXPERIMENT_REPORT.md` | 完整实验报告 |
| `docs/composite_factor_mining_report.md` | 原始因子挖掘报告 |
