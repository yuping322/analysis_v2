# AI-Gen 插件因子集成方案

> Status: living

## 架构

```
lixinger-openapi (AI 引擎)                              analysis_v2 (因子引擎)
═══════════════════════                               ════════════════════════

daily_export/run_daily.py ──写入──→ output/daily/     ai_gen_factors.py ──注册──→ FactorRegistry
  ├─ 取原始数据 (理杏仁 API)               /{date}/         ├─ read_csv("valuation.csv")     ├─ ai_val_upside_pct
  ├─ 调用插件评分函数                      │ *.csv           ├─ read_csv("regime_lab.csv")    ├─ ai_reg_state_id
  └─ 产出标准 CSV                         │ ...              └─ read_csv("flow_microstructure")└─ ... (28个)
                                          └─ meta.json                        │
                                                                            ▼
                                                                  FactorComputer → ML pipeline
                                                                      1071 个因子中 28 个新因子
```

## CSV 格式 (5 个文件)

### 通用规则
- 编码: UTF-8，第一列 `symbol`，数字列 4~6 位小数
- 无数据的股票不写行（不写 NaN/0），文件每天生成（可空表）
- 目录: `output/daily/{YYYY-MM-DD}/{plugin}.csv`

### 1. `valuation.csv`

| 列名 | 类型 | 对应因子 | 说明 |
|------|------|----------|------|
| `symbol` | str | key | 股票代码 |
| `upside_pct` | float | `ai_val_upside_pct` | 上涨空间% = (target/current-1)*100 |
| `valuation_confidence` | float 0~1 | `ai_val_confidence` | 置信度 PASS→0.9, ISSUES→0.6, FAIL→0.3 |

### 2. `regime_lab.csv`

| 列名 | 对应因子 | 说明 |
|------|----------|------|
| `market_state_id` | `ai_reg_state_id` | 0=Liquidity,1=Earnings,2=RiskOff,3=Policy,4=Shock |
| `state_confidence` | `ai_reg_confidence` | top_state 后验概率 |
| `liquidity_prob` | `ai_reg_liquidity_prob` | 流动性驱动概率 |
| `earnings_prob` | `ai_reg_earnings_prob` | 盈利驱动概率 |
| `risk_off_prob` | `ai_reg_riskoff_prob` | 避险概率 |
| `policy_prob` | `ai_reg_policy_prob` | 政策主导概率 |
| `shock_prob` | `ai_reg_shock_prob` | 冲击过渡概率 |

### 3. `earnings_gap.csv`（稀疏 — 有事件才出）

| 列名 | 对应因子 |
|------|----------|
| `surprise_fy0` | `ai_earn_surprise` |
| `undertraded_score` | `ai_earn_undertraded` |
| `continuation_score` | `ai_earn_continuation` |
| `continuation_grade_id` | `ai_earn_grade_id` | A=2,B=1,C=0 |

### 4. `forensics.csv`

| 列名 | 对应因子 | 方向 |
|------|----------|------|
| `fragility_score` | `ai_foren_fragility` | **负向** |
| `fragility_band_id` | `ai_foren_band_id` | **负向** Low=0..Critical=4 |
| `fq_score` | `ai_foren_fq` | 正向 |
| `gv_score` | `ai_foren_gv` | 正向 |
| `receivables_risk` | `ai_foren_receivables_risk` | **负向** |
| `ocf_ni_risk` | `ai_foren_ocf_risk` | **负向** |
| `goodwill_risk` | `ai_foren_goodwill_risk` | **负向** |
| `pledge_risk` | `ai_foren_pledge_risk` | **负向** |

### 5. `flow_microstructure.csv`

| 列名 | 对应因子 | 方向 |
|------|----------|------|
| `flow_quality_score` | `ai_flow_quality` | 正向 |
| `flow_regime_id` | `ai_flow_regime_id` | 0=Sustainable,1=Neutral,2=Crowding |
| `source_quality` | `ai_flow_source_quality` | 正向 |
| `stability_score` | `ai_flow_stability` | 正向 |
| `structure_health` | `ai_flow_structure_health` | 正向 |
| `crowding_risk` | `ai_flow_crowding_risk` | **负向** |
| `fragility_risk` | `ai_flow_fragility_risk` | **负向** |

## lixinger-openapi 侧：daily_export/ 目录

```
daily_export/
  run_daily.py    # python -m daily_export.run_daily --date 2026-05-05
  config.py        # 股票池 + 输出目录
  data_fetcher.py  # 从理杏仁 API 取原始数据
  plugin_runners.py # 调用 5 个插件评分函数→填充 CSV
```

## 关键变更: ML 集成

在 `ml/v3/common/factor_config.py` 中加：

```python
FACTOR_FAMILY_MAP["ai_gen"] = [
    "ai_val_upside_pct", "ai_val_confidence",
    "ai_reg_state_id", "ai_reg_confidence", "ai_reg_liquidity_prob",
    "ai_reg_earnings_prob", "ai_reg_riskoff_prob", "ai_reg_policy_prob",
    "ai_reg_shock_prob",
    "ai_earn_surprise", "ai_earn_undertraded", "ai_earn_continuation",
    "ai_earn_grade_id",
    "ai_foren_fragility", "ai_foren_band_id", "ai_foren_fq", "ai_foren_gv",
    "ai_foren_receivables_risk", "ai_foren_ocf_risk", "ai_foren_goodwill_risk", "ai_foren_pledge_risk",
    "ai_flow_quality", "ai_flow_regime_id", "ai_flow_source_quality",
    "ai_flow_stability", "ai_flow_structure_health",
    "ai_flow_crowding_risk", "ai_flow_fragility_risk",
]
```

负向因子 8 个，在训练入参中加：
```python
neg_factors = AI_GEN_NEG_FACTORS  # 从 ai_gen_factors.py 导入
```

## 配置

环境变量: `ANALYSIS_AI_GEN_DIR=/path/to/output/daily`

## 文件清单（analysis_v2 侧新增）

| 文件 | 行数 | 说明 |
|------|------|------|
| `analysis_v2/factors/ai_gen_factors.py` | ~200 | 桥接层，28 个因子注册 + CSV 读取 + compute_batch |
| `tests/generate_mock_ai_gen_data.py` | ~100 | Mock 数据生成器 |
| `tests/mock_ai_gen_output/` | 15 文件 | 3 天×5 插件 mock 数据 |
| `scripts/test_ai_gen_factors.py` | ~210 | 端到端验证 |

**改动:** `__init__.py` +1 行，`config.py` +2 行
