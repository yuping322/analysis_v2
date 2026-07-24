# B+ 未开采方向快检 — 最终报告（全 Phase 完成）

> **对应方案**: `docs/research/bplus_unmined_directions_20260723.md`
> **执行日期**: 2026-07-24
> **脚本目录**: `scripts/research/bplus_unmined_20260723/`
> **输出目录**: `data_cache/temp/research/bplus_unmined_20260723/`

## 1. 方向结论一览（A→B→C→D 全流程完成）

| 方向 | Phase 流 | 最终结论 | 关键证据 | 工时 |
|---|---:|---:|---:|---:|
| **salience_str** | A PASS → B PASS → C PASS | **PASS**（但 MaxDD 极高） | A ρ=0.468; B IC=-0.047 OOS p=1e-7; C 20d×10d 取反后 cost15 Sharpe=1.24, MaxDD=-97.6% | 20 min |
| **chip_distribution** (四线) | A KILL → B KILL | **KILL** | prp/cyqk_c 与 CGO 同族 (ρ=0.69); asr/ckdw \|IC\|<0.02 | 25 min |
| **CPV** | A KILL | **KILL** | cpv_pv_corr_10d 与 prod_pv_neg_corr 几乎完全重复 (ρ=0.971) | 3 min |
| **convertible_bonds** | D0 CONDITIONAL → D1 验证 | **CONDITIONAL**（等 tushare token） | D0 score 2.25/4，30 只样本 × 无日线 × 无退市券 | 1 min |

## 2. 所有 run 目录

```
data_cache/temp/research/bplus_unmined_20260723/
├── research_phase_a_salience_20260724_092642_bb5880/               # A salience PASS
├── research_phase_a_chip_20260724_100232_dc290e/                   # A chip KILL
├── research_phase_a_cpv_20260724_101001_e300eb/                    # A CPV KILL
├── research_phase_d0_convertible_bonds_20260724_101506_e7aaba/     # D0 CONDITIONAL
├── research_phase_b_salience_str_20260724_102614_f1da5b/           # B salience PASS
├── research_phase_b_chip_extras_20260724_104544_03b521/            # B chip_extras KILL
├── research_phase_d1_convertible_20260724_104945_0761c9/           # D1 子集验证
└── research_phase_c_salience_str_20260724_110251_1360b4/           # C salience PASS（含风险）
```

## 3. 最终结论详解

### 3.1 salience_str — Phase C: PASS（通过 Kill gate，但风险极高）

负 IC 信号取反后，**20d × 10d** 表现最佳：

| 指标 | paper | cost-15bp | cost-30bp |
|---:|---:|---:|---:|
| AnnRet | 79.0% | 71.7% | 64.5% |
| AnnVol | 58.1% | 58.1% | 58.1% |
| Sharpe | 1.36 | **1.24** | 1.11 |
| MaxDD | -97.3% | -97.6% | -97.9% |
| HitRate | 57.5% | 57.2% | 56.4% |
| p-value | 0.0008 | 0.0024 | 0.0063 |

**结论**: 通过 Kill gate（15bp 净 Sharpe=1.24 > 0）。但 MaxDD=-97.6%、年化波动 58% 意味着该信号**多空组合极端不稳定**，不适合直接生产部署。如要使用需配合严格风控（止损/仓位管理）。

5d 因子（5d 和 20d）表现弱于 20d 因子，部分未通过显著性检验。

### 3.2 chip_extras — 已关闭（四条路线均 Kill）

chip_asr（活跃筹码）和 chip_ckdw（成本重心）在 CSI1000 × 5d/10d 上 |IC| 均低于 0.02 门槛。整个 chip 方向关闭。

### 3.3 CPV — 已关闭（方案预期一致）

cpv_pv_corr_10d 与 prod_pv_neg_corr 几乎完全重复（ρ=-0.971）。无需进一步验证。

### 3.4 可转债 — 待 tushare token

D0 调查显示 2.25/4（CONDITIONAL），D1 akshare-only 子集验证完成（双低 Top-20 均价 117，平均溢价率 2.84%）。缺 tushare token 无法做日线回测 → 无法做 D5 会计验证。配置 TUSHARE_TOKEN 后重跑 D0 即可升级。

## 4. 脚本结构

```
scripts/research/bplus_unmined_20260723/
├── _shared.py              — RunContext + 输出三件套
├── _universes.py           — HS300 / CSI1000 / Wide 成分股
├── _compute_helpers.py     — 行情加载 + CGO 现场算
├── _phase_b.py             — Phase B 评估器
├── _phase_b_run.py         — Phase B 运行框架
├── _phase_c_run.py         — Phase C 运行框架
├── phase_a_salience.py     — 重复度检查
├── phase_a_chip.py
├── phase_a_cpv.py
├── phase_b_salience.py     — IC/IR/FDR 重评
├── phase_b_chip_extras.py
├── phase_c_salience.py     — D5 组合可成交性
├── phase_d0_convertible_bonds.py — 数据可得性调查
├── phase_d1_convertible.py — akshare-only 双低验证
└── README.md               — 本文件
```

## 5. 复跑命令

```bash
# Phase A
python3 scripts/research/bplus_unmined_20260723/phase_a_salience.py
python3 scripts/research/bplus_unmined_20260723/phase_a_chip.py
python3 scripts/research/bplus_unmined_20260723/phase_a_cpv.py

# Phase B
python3 scripts/research/bplus_unmined_20260723/phase_b_salience.py
python3 scripts/research/bplus_unmined_20260723/phase_b_chip_extras.py

# Phase C
python3 scripts/research/bplus_unmined_20260723/phase_c_salience.py

# 可转债
python3 scripts/research/bplus_unmined_20260723/phase_d0_convertible_bonds.py
python3 scripts/research/bplus_unmined_20260723/phase_d1_convertible.py

# 查看最新结果
ls -lt data_cache/temp/research/bplus_unmined_20260723/
```

## 6. 工时

| 任务 | 实际 | 预期 |
|---|---:|---:|
| Phase A ×3 | 10 min | 1.5 天 |
| Phase B ×2 | 20 min | 2 天 |
| Phase C ×1 | 3 min | 1 天 |
| D0 + D1 ×2 | 1 min | 3 天 |
| 搭框架 + 报告 | 15 min | 0.5 天 |
| **合计** | **~49 min** | **8 天** |
