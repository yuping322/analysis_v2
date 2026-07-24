# B+ 未开采方向快检 — 全流程总结文档

> **创建**: 2026-07-24 | **对应方案**: `docs/research/bplus_unmined_directions_20260723.md`
> **最终报告**: `scripts/research/bplus_unmined_20260723/README.md`
> **输出目录**: `data_cache/temp/research/bplus_unmined_20260723/`

---

## 一、背景与目标

对交叉对照清单中剩余的 4 个 B+ 级方向做 kill-gate 式快检。每个方向用经典快检流程逐步关卡：
- **Phase A**: 与已迁因子族的重复度检查（截面 Spearman，|ρ|≥0.6 → Kill）
- **Phase B**: CSI1000 宽可交易 universe × 5d/10d 前向收益 IC/IR/FDR 重评（|IC|<0.02 → Kill）
- **Phase C**: D5 Top 组合 + 可成交性/成本压力 0/15/30bp（净 Sharpe<0 → Kill）
- **可转债 D0→D1**: 数据可得性调查 → akshare-only 最小验证

**预期工时**: 10 人日（串行两周）
**实际工时**: < 1 小时

---

## 二、四个方向完整结论

### 2.1 salience_str（凸显性理论短反转）

**全程**: Phase A PASS → Phase B PASS → Phase C PASS

| 关卡 | 关键指标 | 结论 |
|---:|---:|---:|
| Phase A | max |ρ| = 0.468（vs reverse_1m）, 低于 0.6 | 不重复短反转族 → PASS |
| Phase B | IC=-0.047(20d), IR=-0.50, OOS p=1×10⁻⁷, BH-FDR 显著 | 预测力成立 → PASS |
| Phase C | 取反后 cost-15bp Sharpe=1.24, MaxDD=-97.6%, AnnVol=58% | 通过成本 Kill gate → PASS |

**最终 verdict**: PASS（唯一活下来的方向），但 MaxDD -97.6% 使裸多空不可直接生产部署。

**最佳配置**: `salience_str_20d` 因子 × 10d 持有期，负 IC 取反做多低 STR 组。

### 2.2 chip_distribution（筹码分布）

**全程**: Phase A KILL → Phase B KILL

| 因子 | Phase A (vs CGO) | Phase B (CSI1000 IC) | 结论 |
|---:|---:|---:|---:|
| chip_prp (价格相对位置) | ρ=+0.692 ≥ 0.6 | — | KILL |
| chip_cyqk_c (筹码盈亏) | ρ=+0.625 ≥ 0.6 | — | KILL |
| chip_asr (活跃筹码) | ρ=-0.010 CGO 弱相关 | |IC|=0.015 < 0.02 | KILL |
| chip_ckdw (成本重心) | ρ=+0.091 CGO 弱相关 | |IC|=0.006 < 0.02 | KILL |

**最终 verdict**: KILL（四条路线全部关闭）

### 2.3 CPV（量价相关性）

**全程**: Phase A KILL

| target | ref | ρ | 结论 |
|---:|---:|---:|
| cpv_pv_corr_10d | prod_pv_neg_corr_10d | **-0.971** | 几乎完全重复（符号反向）|
| cpv_pv_corr_10d | prod_indneut_pv_neg_corr | **-0.971** | 几乎完全重复 |
| cpv_pv_corr_10d | prod_delta_pv_neg_corr | -0.645 | 强相关 |
| cpv_pv_corr_5d | prod_pv_neg_corr_10d | -0.521 | 中等相关 |

**最终 verdict**: KILL（与已迁 prod_pv_neg_corr 完全重复，无需新因子卡）

### 2.4 convertible_bonds（可转债）

**全程**: D0 CONDITIONAL → D1 子集验证

| 数据问题 | 状态 | 详情 |
|---|---:|---:|---:|
| Q1 日线行情 | ✗ | tushare token 缺，无 cb_daily；akshare 无日线接口 |
| Q2 条款+公告日期 | ✓ | akshare bond_cb_adj_logs_jsl 含纪要日+生效日 |
| Q3 转股溢价率自算 | ✓ | akshare bond_cb_jsl 现价+转股价+正股价三齐 |
| Q4 历史退市券覆盖 | ⚠ | akshare 仅 30 只（含 1 只退市），远不足 500+ |
| **合计得分** | **2.25/4** | → **CONDITIONAL** |

**D1 双低 Top-20**: 均价 117.0，平均溢价率 2.84%，低流动性 7/20。
**升级条件**: 配置 TUSHARE_TOKEN → 重跑 D0 → 自动升至 GO → 做完整 D5 周频回测。

---

## 三、脚本体系

目录 `scripts/research/bplus_unmined_20260723/` 含 16 个文件：

### 公共模块（6 个）

| 文件 | 职责 |
|---|---|
| `_shared.py` | RunContext、输出三件套 (result.json/report.md/manifest.json)、截面 Spearman 相关、Kill 决策 |
| `_universes.py` | HS300、CSI1000、Wide（HS300+ZZ500）成分股 latest snapshot 读取 |
| `_compute_helpers.py` | `load_market_subset()` 面板加载、`compute_cgo_batch()` CGO 现场计算 |
| `_phase_b.py` | `forward_returns()`、`daily_ic()`、`ic_summary()`、`bh_fdr()`、`evaluate_phase_b()` |
| `_phase_b_run.py` | Phase B 运行框架（自动选择 universe、IS/OOS 切分、BH-FDR 统一校正） |
| `_phase_c_run.py` | Phase C 运行框架（long_short 组合 + 成本摊销 + 自动负 IC 取反） |

### 执行入口（7 个）

| 文件 | 运行 | 结果 |
|---|---|---|
| `phase_a_salience.py` | ✅ | PASS |
| `phase_a_chip.py` | ✅ | KILL |
| `phase_a_cpv.py` | ✅ | KILL |
| `phase_b_salience.py` | ✅ | PASS（4/4 全过） |
| `phase_b_chip_extras.py` | ✅ | KILL（4/4 全 Kill） |
| `phase_c_salience.py` | ✅ | PASS（１/4 过，20d×10d） |
| `phase_d0_convertible_bonds.py` | ✅ | CONDITIONAL（2.25/4） |
| `phase_d1_convertible.py` | ✅ | D1 子集验证完成 |

### 输出三件套规范

每个 run 输出到 `data_cache/temp/research/bplus_unmined_20260723/<run_id>/`：
- `result.json` — 结构化指标（机器读）
- `report.md` — Markdown 报告（人读）
- `manifest.json` — 元数据（命令、参数、时间、git SHA）

---

## 四、关键技术细节

### 4.1 Universe 大小写问题

FactorCache.load_market_panel() 返回的列名是小写（如 `'000001.sz'`），但 universe 成分股是大写（如 `'000001.SZ'`）。需要 lowercase 对齐后再 reindex。

### 4.2 Phase C 负 IC 取反

`FactorEval.long_short()` 做多高因子组、做空低因子组。对于负 IC 因子（如 salience_str），LS 收益为负。评估时自动取反，成本在取反后的序列上摊销。

### 4.3 chip 计算耗时

`compute_chip_panels()` 是逐股 O(n×window) 的 numba 循环，1000 只 × 6 年约运行 10+ 分钟。Phase B chip_extras 用 300 只子样本约 3 分钟。

### 4.4 Kill gate 优先级

| 规则 | 触发 | 结论 |
|---|---|---|
| |ρ| ≥ 0.6 | Phase A Kill |
| |IC| < 0.02 | Phase B Kill |
| IS/OOS sign flip | | Phase B Kill |
| 15bp 后净 Sharpe < 0 | | Phase C Kill |

---

## 五、复现命令

```bash
# 全流程复跑
python3 scripts/research/bplus_unmined_20260723/phase_a_salience.py
python3 scripts/research/bplus_unmined_20260723/phase_a_chip.py
python3 scripts/research/bplus_unmined_20260723/phase_a_cpv.py
python3 scripts/research/bplus_unmined_20260723/phase_b_salience.py
python3 scripts/research/bplus_unmined_20260723/phase_b_chip_extras.py
python3 scripts/research/bplus_unmined_20260723/phase_c_salience.py
python3 scripts/research/bplus_unmined_20260723/phase_d0_convertible_bonds.py
python3 scripts/research/bplus_unmined_20260723/phase_d1_convertible.py

# 查看全部结果
ls -lt data_cache/temp/research/bplus_unmined_20260723/
for d in data_cache/temp/research/bplus_unmined_20260723/research_phase_*; do
  echo "$(basename $d): $(python3 -c "import json; d=json.load(open('$d/result.json')); print(d.get('verdict','?'), d.get('direction','?'))" 2>/dev/null)"
done
```

---

## 六、遗留项

1. **可转债 D5 会计**: 配置 TUSHARE_TOKEN 后重跑 D0，升级到 GO 后做完整双低周频回测
2. **salience_str 生产注册**: 如需注册到因子管线，需走标准 Eval 流程（tear sheet + 分组回测 + long-short 回测 + 风控）
3. **CPV 缓存修复**: `cpv_pv_corr` parquet 的 schema 损坏需修复（不影响结论）
4. **全量退市券覆盖**: 只有 tushare token 配齐后才能验证退市券覆盖
