# ✅ IMPLEMENTED: CLI `evaluate` 子命令 — 因子评估永久化方案

> **状态**: ✅ 全部 Phase 1 核心功能已完成并验证通过

---

## 实现总结

### 新增文件 (7个)

| 文件 | 行数 | 功能 |
|------|------|------|
| `analysis_v2/evaluation/cli/__init__.py` | 0 | 包标记 |
| `analysis_v2/evaluation/cli/config.py` | 168 | EvaluationConfig (pydantic + YAML) |
| `analysis_v2/evaluation/cli/discovery.py` | 270 | FactorDiscovery — 1201因子自动发现 |
| `analysis_v2/evaluation/cli/loader.py` | 237 | DataLoader — parquet→面板 |
| `analysis_v2/evaluation/cli/engine.py` | 370 | EvaluationEngine — 串行/并行评估 |
| `analysis_v2/evaluation/cli/reporter.py` | 445 | ReportGenerator — CSV/JSON/HTML |
| `analysis_v2/evaluation/cli/cmd_evaluate.py` | 134 | CLI 入口 |

### 修改文件 (0.5个)

| 文件 | 改动 |
|------|------|
| `analysis_v2/cli.py` | +30行 (import + subparser + dispatch) |
| `run_factor_evaluation.py` | docstring 标记为 DEPRECATED |

### 保留未实现 (Phase 2/3)

- [ ] 增量评估 `IncrementalEvaluator`
- [ ] `--save-config` 生成默认配置
- [ ] 进度条
- [ ] 自动重试失败的因子

---

## E2E 验证结果

```
$ python -m analysis_v2.cli evaluate --factors ma_5,rsi_14 --output csv --workers 2

Factor index built: 1201 factors found in 15 categories
Filtered to 2 factors: ['ma_5', 'rsi_14']
Evaluation complete: 2/2 factors evaluated in 181s
Outputs:
  evaluation_results/factor_evaluation_results.csv
```

**三大输出格式均验证通过**: CSV (37列) / JSON (结构化) / HTML (plotly交互式)

### 与旧脚本对比

| 指标 | 旧 `run_factor_evaluation.py` | 新 `evaluate` CLI |
|------|------------------------------|-------------------|
| 发现因子数 | 44 (采样) | **1201** (全量) |
| 筛选能力 | ❌ 无 | ✅ `--factors` / `--top` |
| 并行度 | ✅ Pool.map | ✅ Pool.map + 分批 |
| 输出格式 | CSV only | CSV + JSON + HTML |
| 配置 | 硬编码 | YAML + argparse |
| 可复用性 | 临时脚本 | 永久 CLI 子命令 |

---

## 后续计划

1. **增量评估**: `--incremental` 只评估新增因子 (Phase 2)
2. **性能优化**: 大数据量 200+ 因子时按需加载面板 (Phase 3)
3. **配置持久化**: `--save-config` 命令 (Phase 3)
