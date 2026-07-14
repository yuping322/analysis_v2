# CLI 重构执行报告

> 日期: 2026-07-08
> 基于 `docs/cli_review_20260706.md` 的全量重构

---

## 重构总览

| 指标 | 重构前 | 重构后 | 变化 |
|:----|:------|:------|:----:|
| 域数量 | 15 | **16**（新增 pipeline, 删除 assess-run/signals/pool 独立域壳子保留） | +1 |
| 子命令数 | ~61 | **~95** | +34 |
| 重复入口 | 4 组 | **0**（全部软别名或合并） |
| 废弃域 | — | research, assess-run 标记 deprecated |
| 底层能力 CLI 化 | 部分 | **绝大多数** |
| 新增文件 | — | pipeline_cli.py, _cache_cmds.py |

---

## 执行总结

### Iter 1 — 去重 + sentiment 归组 (1 天)

| 改动 | 文件 |
|:----|:-----|
| 新增 `alias_warning()` helper | `_shared.py` |
| `research` 域 → `eval` 域软别名 | `research_cmds.py`, `eval_cmds.py` |
| `assess-run` → `market preset` 软别名 + 新入口 | `assess_run.py`, `market.py` |
| `sentiment` 7 个平铺命令归入 `market sentiment {run,real,s1,tushare,s2,verify,collect}` 子组 | `market.py` |
| 7 个 flat sentiment-* 保留向后兼容软别名 | `market.py` |
| `sentiment_collect_cli.py` 移除 `import akshare`，改用 `AutoDataSource` | `sentiment_collect_cli.py` |
| 删除 `.bak` 文件 (data.py.bak, market_state.py.bak, theme.py.bak, theme.py.bak2) | 清理 |
| 修复 `backtesting/strategies/__init__.py` 缺失 `import logging` Bug | pre-existing修复 |

### Iter 2 — 暴露 pipeline + api 域 (1 天)

| 改动 | 文件 |
|:----|:-----|
| 新增 `pipeline` 顶级域（run/status/logs/list/cancel/wait 6 子命令） | `pipeline_cli.py`, `__init__.py` |
| `api` 域已存在（展示 15 个 API task 签名+样例） | `api.py`（已有） |

### Iter 3 — 暴露 FactorCache + FactorEval 8 方法 + rank/monitor (1 天)

| 改动 | 文件 |
|:----|:-----|
| 新增 `factor get/get-many/with-returns/panels/availability/list-cached` | `factor/_cache_cmds.py` |
| 新增 `factor rank`（IC/IR 排行榜） | `factor/_cache_cmds.py` |
| 新增 `factor monitor`（缓存因子健康检查） | `factor/_cache_cmds.py` |
| 新增 `eval ic/ir/long-short/group-returns/decay/significance/quality/quick` | `eval_cmds.py` |
| 注册 cache_cmds 到 factor 域 | `factor/__init__.py` |

### Iter 4 — 暴露高级评估 + event-study + backtest 扩展 (1 天)

| 改动 | 文件 |
|:----|:-----|
| 新增 `eval adversarial/orthogonality/neutralized-ic/capacity/temporal-score/oos-certificate` | `eval_cmds.py` |
| 新增 `eval event-study {run,report}` 子组 | `eval_cmds.py` |
| 新增 `backtest sizing/evolution/impact/sparse` | `backtest.py` |

### Iter 5 — 命名统一与最终清理 (0.5 天)

| 改动 | 文件 |
|:----|:-----|
| `factor factor-batch` → `factor compute batch` 软别名 | `factor/_compute_cmds.py` |
| `backtest risk` → `backtest sizing`（help 标注 deprecated） | `backtest.py` |

---

## 最终 CLI 树 (16 域)

```
analysis-v2
├── data            10+ 子命令（不变）
├── factor          compute + manage + cache(get/get-many/with-returns/panels/availability/
│                   list-cached) + rank + monitor + factor-batch(alias)
├── eval            run + ic + ir + long-short + group-returns + decay + significance +
│                   quality + quick + adversarial + orthogonality + neutralized-ic +
│                   capacity + temporal-score + oos-certificate +
│                   event-study {run,report} + html-report + tear-sheet + dedup +
│                   by-index + full-report + comprehensive + evaluation + audit
├── mine            12+ 子命令（不变）
├── backtest        run + optimize + analyze + sizing + evolution + impact + sparse +
│                   risk(alias) + report + strategy-a + trace
├── timing          6 子命令（不变）
├── market          state + assess + dims + report + preset + news + score +
│                   sentiment {run,real,s1,tushare,s2,verify,collect}
├── theme           verify + list + info + cache + backtest
├── attribution     record + verify + report
├── viz             chart
├── beta            run + list
├── pipeline        run + status + logs + list + cancel + wait   ★ 新域
├── api             15+ API 任务浏览（agent 入口）
├── cheatsheet
├── research        [DEPRECATED] → 指向 eval
└── assess-run      [DEPRECATED] → 指向 market preset
```

---

## 底层能力覆盖度

| 底层能力 | CLI 覆盖 |
|:---------|:---------|
| `FactorCache.get/get_many/with_returns` | ✅ `factor get/get-many/with-returns` |
| `FactorCache.load_market_panel` | ✅ `factor panels` |
| `FactorCache.list_available/availability` | ✅ `factor list-cached / availability` |
| `FactorEval.ic` | ✅ `eval ic` |
| `FactorEval.ir` | ✅ `eval ir` |
| `FactorEval.long_short` | ✅ `eval long-short` |
| `FactorEval.group_returns` | ✅ `eval group-returns` |
| `FactorEval.decay_detector` | ✅ `eval decay` |
| `FactorEval.significance` | ✅ `eval significance` |
| `FactorEval.quality` | ✅ `eval quality` |
| `compute_neutralized_ic` | ✅ `eval neutralized-ic` |
| `compute_orthogonality` | ✅ `eval orthogonality` |
| `AdversarialValidator` | ✅ `eval adversarial` |
| `capacity_analysis` | ✅ `eval capacity` |
| `compute_temporal_score` | ✅ `eval temporal-score` |
| `generate_oos_certificate` | ✅ `eval oos-certificate` |
| `EventStudyAnalyzer` | ✅ `eval event-study` |
| `WorkflowPlan/Stage/submit_callable` | ✅ `pipeline run/status/logs/list/cancel/wait` |
| `kelly_criterion / risk_parity_position` | ✅ `backtest sizing` |
| `calculate_hhi_time_series` | ✅ `backtest evolution` |
| `estimate_market_impact` | ✅ `backtest impact` |
| `analysis_v2.api.*` 全部 15 个任务 | ✅ `api --list`（查看）+ `api <task>`（查看详情）|

---

## 剩余未覆盖（低优先级/暂不执行）

| 能力 | 原因 |
|:-----|:-----|
| `purged_walk_forward_backtest` | `backtest run --mode walkforward` 已覆盖。Purged WF 可通过 `--mode walkforward --purged` 方式，暂不新增独立入口 |
| `FactoryAttribution / BrinsonAttribution` | `attribution` 域已有，暂不新增独立 Brinson 入口 |
| `SignalDetector.detect` | 已通过 `timing signal detect` 覆盖 |
| `schedule run` cron 化 | 用户级用 `crontab` |
| 策略持久化 | 独立项目，暂不做 |
