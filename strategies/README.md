# strategies/ — analysis_v2 上构建的最优实盘 alpha 落地

> **目标**：在 analysis_v2 的 FactorCache + FactorEval 基础设施上，提升
> testlixingren 中验证过的 5 个方向，**用全 A 股（~3000+）样本**，
> **复用 analysis_v2 的 1432 个预计算因子**，做出可实盘的 alpha 策略。
>
> 这是把"用户分析中最佳深度挖掘方向"在真正全样本上落地。

## 一键运行

```bash
uv run python3 strategies/run_all.py --start 2024-01-01 --end 2025-12-31 --top-n 30 --hold-days 5
```

输出: `strategies/reports/<run_id>/`
- `report.md` — 5 策略对比报告
- `result.json` — 结构化指标
- `equity_curves.png` — 资金曲线对比图
- `regime_distribution.png` — 市场状态分布图

## 5 个策略（按用户分析的可实盘性排序）

| ID | 文件 | 思路 | 用户分析中对应方向 |
|---|---|---|---|
| s1 | `s1_regime_conditional.py` ⭐ | 4 态分类（bull/bear/sideways/high_vol）→ 不同因子权重 | "最该深挖方向①" |
| s2 | `s2_dynamic_weights.py` ⭐ | 60 天滚动 IC → IR 加权，"IC 翻倍" | "最该深挖方向②" |
| s3 | `s3_fscore_quality.py` | 5 因子 F-Score + Piotroski 风格合成 | "最该深挖方向③ SUE/F-Score" |
| s4 | `s4_low_vol_defensive.py` | 低波 + 反转 + 动量 跨市场家族 | 第二梯队防御底仓 |
| s5 | `s5_single_factor_baseline.py` | momentum / residual_vol / f_score 单因子基线 | 用于对照 |

## 模块结构

```
strategies/
├── README.md              # 本文件
├── run_all.py             # 一键端到端管线
├── data_loader.py         # 用 FactorCache 加载 + regime 标注
├── backtest.py            # 向量化回测引擎（含成本）
├── reporting.py           # 报告生成（report.md / png / json）
├── s1_regime_conditional.py
├── s2_dynamic_weights.py
├── s3_fscore_quality.py
├── s4_low_vol_defensive.py
└── s5_single_factor_baseline.py
```

## 对比 testlixingren quant_lab 的提升

| 维度 | testlixingren quant_lab | 本实现 |
|---|---|---|
| 样本 | 35 只蓝筹 | ~3000 只全 A 股 |
| 因子 | 30+ 自写 | 复用 1432 个预计算因子 |
| Regime 检测 | 自写三态 | analysis_v2 RegimeConfig 4 态分类器 |
| 数据加载 | pd.read_pickle 遍历 | FactorCache 标准 API |
| IC 评估 | 自写 spearmanr | FactorEval.ic() / ic_summary() |
| 路径 | 项目根目录 | analysis_v2 子目录（AGENTS.md 规范） |

## 设计原则

1. **复用 > 自写**：所有数据/因子/评估都走 analysis_v2 facilities（AGENTS.md 红线）
2. **大样本落地**：用全 A 股，避免蓝筹池假象
3. **保守监管**：含交易成本（双边 16bp），无前视偏差（T 日信号 → T+1 日成交）
4. **可重现**：所有结果写入 reports/<run_id>/，含 result.json + manifest
