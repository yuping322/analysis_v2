# 市场评估模块迁移方案

## 背景

原有的市场评估代码散落在 `scripts/` 目录的独立脚本中，缺乏统一入口、参数结构化、和模块间依赖管理。本迁移方案将其整理为 `analysis_v2/evaluation/market_assessment/` 子模块。

## 现状 vs 目标

| 维度 | 现状 (scripts/) | 目标 (evaluation/market_assessment/) |
|------|----------------|-----------------------------------|
| 入口 | 6+ 个独立脚本 | `run_all.py` 统一入口 |
| 8 维常量 | 散落在各脚本中 | `__init__.py` 集中定义 |
| 输出 | `data_cache/temp/...` | 统一 `data_cache/temp/evaluation/market_analysis/` |
| 可复用性 | 只能 `python3 scripts/xxx.py` | 可 `from evaluation.market_assessment import X` |
| 测试性 | 无 | 每个函数可独立 import |
| 参数化 | 硬编码路径 | 全部通过函数参数传入 |

## 迁移文件对照

### 已迁移 (642 行)

| 新位置 | 行数 | 来源 | 说明 |
|--------|------|------|------|
| `__init__.py` | 11 | 新建 | DIMENSION_8/13/DEPRECATED 常量 |
| `dim_significance.py` | 146 | `scripts/merged_dim_alpha_analysis.py` (70%) + `scripts/historical_alpha_significance.py` (30%) | t-test + FDR + 滚动显著性 |
| `dim_framework.py` | 172 | `scripts/validate_8factor_framework.py` (80%) + `scripts/compare_4d_vs_13d.py` (20%) | PCA + 正交性 + 市况分层 + 滚动稳定性 |
| `factor_audit.py` | 84 | `scripts/factor_dimension_audit.py` (100%) | 因子盘点/冗余/IC 汇总 |
| `blind_spot.py` | 78 | `scripts/validate_blind_spots.py` (100%) | 行业/宏观/分红/市场状态验证 |
| `analyst_supplement.py` | 76 | `scripts/data/backfill_analyst_data.py` + `build_analyst_panel.py` + `recompute_analyst_dim.py` | 数据状态检查 |
| `run_all.py` | 75 | 新建 | 统一入口 |

### 待迁移 (留在 scripts/ 暂不迁移)

| 脚本 | 行数 | 说明 |
|------|------|------|
| `scripts/eight_dim_eval.py` | 60 | 8 维 alpha CLI 评估 (已复用 `analysis_v2/evaluation/eight_dimensions.py`) |
| `scripts/deeper_dim_pattern_analysis.py` | full | 深层 PCA/聚类/季节性 — 合入 dim_significance 了吗? 待检查 |
| `scripts/validate_8factor_framework.py` | 250 | 已有 `dim_framework.py` 覆盖核心逻辑，次要细节待合并 |
| `scripts/patch_validate_8f.py` | 30 | 补丁脚本 — 不迁移 |

### 不需要迁移

| 脚本 | 原因 |
|------|------|
| `scripts/data/backfill_analyst_data.py` | 一次性数据下载 (仅需运行次) |
| `scripts/data/build_analyst_panel.py` | 数据预处理，不是评估逻辑 |
| `scripts/data/recompute_analyst_dim.py` | 已产生 `merged_daily_alpha.csv`，`dim_significance.py` 直接读结果 |

## 使用方式

### 一次性跑全部

```bash
uv run python3 -c "from analysis_v2.evaluation.market_assessment.run_all import run; run()"
```

### 只跑某个模块

```bash
uv run python3 -m analysis_v2.evaluation.market_assessment.dim_significance
uv run python3 -m analysis_v2.evaluation.market_assessment.dim_framework
uv run python3 -m analysis_v2.evaluation.market_assessment.factor_audit
uv run python3 -m analysis_v2.evaluation.market_assessment.blind_spot
```

### 在代码中 import

```python
from analysis_v2.evaluation.market_assessment import DIMENSION_8
from analysis_v2.evaluation.market_assessment.dim_significance import run_significance

result = run_significance(dims=DIMENSION_8)
print(result[["dim", "mean", "t", "fdr_sig"]])
```

### CI/定时任务

```bash
# crontab 每周一跑
uv run python3 -c "from analysis_v2.evaluation.market_assessment.run_all import run; run()" \
  > data_cache/temp/evaluation/market_analysis/weekly_report_$(date +%Y%m%d).md
```

## 数据依赖

```
merged_daily_alpha.csv           ← recompute_analyst_dim.py (已跑)
market_analysis_summary.csv       ← 市场快照流水线 (20d)
market_analysis_8w/*.csv          ← 市场快照流水线 (40d)
factor_audit/factor_*.csv         ← factor_dimension_audit.py (已跑)
blind_spot_validation/*.csv       ← validate_blind_spots.py (已跑)
analyst_panel.csv                 ← build_analyst_panel.py (已跑)
```

所有数据文件已存在于 `data_cache/`，评估模块在 10 秒内完成。

## 使用 8 维度精简框架

当前默认使用以下 8 维度:

| 角色 | 维度 | FDR 显著 | 来源 |
|------|------|---------|------|
| **核心 4** | Defense (防御底仓) | ns | 10 年熊市防御组 |
| | Alpha (进攻 Alpha) | **FDR** | 牛市 +57bp |
| | SMB (小盘) | **FDR** | 唯一全期正 alpha |
| | Theme (短线题材) | **FDR** | 情绪指标 |
| **高正交 4** | CashFlow (现金流质量) | ns | 86.8% 正交性 |
| | Leverage (杠杆风险) | Nom | 偿债能力独立信号 |
| | Efficiency (运营效率) | **FDR** | 10 年 FDR 显著 |
| | Liquidity (流动性偿债) | ns | 0.81 leverage 互补 |

可随时通过 `DIMENSION_8` 常量调整 —— 若后续验证发现某个维度需要替换，只改 `__init__.py` 里的列表即可。
