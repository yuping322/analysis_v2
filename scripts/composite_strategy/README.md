# Composite Strategy 生产管道

> 在 `scripts/` 中实现, 不动 `analysis_v2/` 代码。
>
> 将 `docs/composite_factor_productionization.md` 方案落地为日频管道。

## 文件

```
scripts/composite_strategy/
├── __init__.py              # 包标记
├── README.md                # 本文件
├── register.py              # 运行时注册 4 composite + ens_equal
├── compute.py               # 并发计算 composite 面板
├── evaluate.py              # IC/IR/分组收益评估
├── export_v3.py             # 导出 v3 训练 CSV
└── daily_pipeline.sh        # 端到端日频调度脚本
```

## 用法

### 1. 注册复合因子 (仅需一次, 重启后需重新 import)

```bash
uv run python3 scripts/composite_strategy/register.py
```

### 2. 计算复合因子面板

```bash
# 并发按月分片计算
uv run python3 scripts/composite_strategy/compute.py \
    --start 2026-01-01 --end 2026-06-30 --workers 4

# 输出: output/composite_strategy/composites/{name}.parquet (5 个)
```

### 3. IC 验证

```bash
uv run python3 scripts/composite_strategy/evaluate.py \
    --from-parquet output/composite_strategy/composites/*.parquet \
    --start 2026-01-01 --end 2026-06-30
```

### 4. 导出 v3 CSV

```bash
uv run python3 scripts/composite_strategy/export_v3.py

# 输出: data_cache/ml_data/factors/{year}/factors_{YYYYMMDD}.csv
```

### 5. 端到端

```bash
# 单日
bash scripts/composite_strategy/daily_pipeline.sh 2026-06-30

# 多月
bash scripts/composite_strategy/daily_pipeline.sh 2026-01-01 2026-06-30
```

### 6. crontab (每日)

```cron
30 15 * * 1-5 cd /path/to/analysis_v2 && \
  bash scripts/composite_strategy/daily_pipeline.sh \
  >> logs/composite_strategy/cron.log 2>&1
```

## 配方

来自 `mine_composite_r3.py` 的 4 个复合因子 + ens_equal:

| Composite | 因子 | 权重 | 门控 |
|-----------|------|------|------|
| mf_rev | amount, volume, vpt_12, force_index_ma, champion_gen_1 | -0.35/-0.25/-0.15/-0.15/+0.10 | 无 |
| aplus_emac_gate | champion_gen_{1,7,8}, emac_120, bbic, amount, volume | +0.25/+0.18/+0.18/+0.15/+0.12/-0.07/-0.05 | emac_120 |
| champ_trend | champion_gen_{1,10}, emac_120, bbic, amount, volume, force_index_ma | +0.20/+0.15/+0.20/+0.15/-0.15/-0.10/-0.05 | 无 |
| pure_mf_gate | amount, volume, vpt_12, force_index_ma, champion_gen_1 | -0.30/-0.25/-0.15/-0.15/+0.15 | bbic |
| ens_equal | 4 composite 等权 rank 集成 | — | — |

## 输出约定

| 输出 | 路径 | 格式 |
|------|------|------|
| Composite 面板 | `output/composite_strategy/composites/{name}.parquet` | date×symbol Panel |
| IC 评估 | `output/composite_strategy/eval/composite_ic_results.json` | JSON |
| v3 CSV | `data_cache/ml_data/factors/{year}/factors_{YYYYMMDD}.csv` | 逐日 CSV |

## 演进建议

| Phase | 内容 | 先决条件 |
|-------|------|---------|
| P0 | 定期运行 `--start 2026-01-01 --end TODAY` 监控 IC | 现有脚本 |
| P1 | 接入 v3 ML 训练 (`analysis_v2.ml.v3.ml.train_daily_model`) | v3 模型可用 |
| P2 | 接入 v3 live predictor 选股 | v3 训练完成 |
| P3 | 实盘通道 (paper exchange) | P2 稳定 |

## 已知问题

1. champ 因子 IC 低于报告值 (~0.02 vs ~0.10) — 原因是单日无法计算 rolling EMA/mean,
   champion 因子计算方式是简化版
2. 当前 compute 是手动实现的, 未使用 factor_batch 引擎
3. 7 天内的 IC 评估不具统计意义 (需 ≥ 60 天)
