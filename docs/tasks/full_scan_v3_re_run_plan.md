# 因子全库扫描 v3 重跑方案

**生成时间**：2026-07-22
**只改分析仓库，不改任何用户代码文件**（本文件是规划，落地另起 PR）
**前置任务**：`data_cache/temp/evaluation/full_scan_20260708/` 全量评估复盘

---

## 0 ｜ Why 要重跑

| check | 现象 | 是否阻断性 | 建议 | 优先级 |
|:------|-------|:----------|------|:-------|
| **P1 vs P2 IR 大翻车** (`reverse_1m` -1.16 vs +4.31) | 两个 IC 评估器算法/截面对齐/前向填充全不一致 | 必须修 | 统一 `FactorEval.ic()` 作为唯一评估器 | P0 |
| **宏观/时序因子广播同值 → P2 NaN** | `gold_ts_momentum`/`shibor_1m`/`cycle`/`gdp_yoy` 等 5 个 | 必须修 | 5 个宏观时序剔除出扫描通道，单独做时序稳定性 | P0 |
| **rets 构造 `shift(-1).fillna(0)`** | 最后一日收益人为改成 0，产生样本污染 | 可选 | 改为 `close.pct_change()` 再 `reindex` 丢最后一日 | P1 |
| **没有 FDR 校正且阈值过宽** | 1027 因子同时做 t 检验 → Family-wise type-I error 膨胀 | 可选 | 接入 `evaluator.significance()` + Benjamini-Hochberg | P1 |
| **Gate 阈值过宽，不分池子** | 当前 `abs(mean_ic)>0.02 & abs(IR)>0.3 & cov>0.3` → 17/30 通过几乎全是技术动量同义词 | 改配置 | 池子 + 多维度阈值：`|IR|>1.0 & n_dates>40 & p_value<0.05 & ic_decay>-0.1 & FDR<0.1` | P1 |
| **全市场 5000+ 池子 IR 普遍 ≤ 0.04，过滤掉好因子** | n_stocks>5000 的 723 个因子 IR 中位 0.040，top 才 1.34 | 结构性 | 增加 HS300/ZZ500/ZZ800/ZZ1000/全 A 5 池子；给每因子挑"最佳表现"池；再交集 | P2 |
| **缺估值大类（prod / qlib_alpha158 固定为空）** | `consolidated_v3/2026/` schema 里没有 `prod_*`、`qlib_alpha158_*`、估值类仅 `pbratio`/`percentile_*` | 先调研 | 先用当前池子跑权重评估版；额外把 `factors_production.parquet`、`factors_financial.parquet` 单独批次跑（以后补） | P1 |
| **性能瓶颈 I/O 放大 23 h → <2 h** | 现行逐因子 `FactorCache.get(...)` → 1027×135 ≈ 14w 次小 I/O，cache 内多次 listdir + read_schema + dtype cast + pivot | 必须修 | 强制用 `cache.get_many(...)` 一次拉出 1027 个因子，断点改为按大批写盘 | P0 |

---

## 1 ｜ 立即可做的代码微修（6 处，全部在 `scripts/_full_eval_v3.py`）

| 位置 | 当前行 | 现象 | 修改方案 | 何时验证 |
|---|---|---|---|---|
| **池子定义** | （无） | 当前脚本无池子概念 | 加常量 `UNIVERSES = {"hs300":"000300.SH", "zz500":"000905.SH", "zz800":"000906.SH", "zz1000":"000852.SH", "a_sh":"000985.SH"}` | 见 §2-1 |
| **P0 评估器统一** | line 93 用 `fast_ic_eval(...)` | P1/P2 算法不一致 → IR 翻号 | P1 改用 `evaluator = FactorEval(); ic_series = evaluator.ic(panel, rets); ic_summary = evaluator.ic_summary(ic_series)`，与 P2 同源 | `time python3 scripts/_full_eval_v3.py` 后打印 top30 与 gate 对齐 |
| **宏观黑名单** | line 82 遍历 all_names | 广播宏观时序被当截面因子 | 加 `BLACKLIST_MACRO_TS = {"gold_ts_momentum","shibor_ts_momentum","shibor_1w","gdp_yoy","cycle_phase"}`；出现即 skip | 脚本跑完后 grep macro_ts 为空 |
| **NaN 兜底加严** | line 83-88 | 加载失败放过 | 在 `f is not None and not f.empty` 后追加 `and f.notna().sum().sum() > 100` | P1 里 `n_dates<10` 行为 0 |
| **批量 I/O 优化** | line 77 `CHUNK = 50`；line 82-110 chunk 交替 | 每批只拉 50 因子；chunk 以 135 文件形式读盘 | 改为 `cache.get_many(all_names, START, END)` **一次性** 全集拉到内存；按 800 因子/批写盘 | 单批 800 因子最后 run；run 时间降到 6700s 以内 |
| **FDR 校正（可选）** | line 164 `mean_ic`/`ir`/`coverage` | 1027 因子同时 t 检验，Family-wise error 膨胀 | 加 `from statsmodels.stats.multitest import multipletests; _, qvals, _, _ = multipletests(df['ic_pvalue'].dropna(), alpha=0.05, method='fdr_bh'); df['fdr_qval'] = qvals` | df 多一列，打印 FDR 校正后实际 q<0.1 有多少 |
| **rets 末尾修正** | line 64 `close.pct_change().shift(-1).fillna(0)` | 最后一日 fillna(0) 进样本 | `rets = close.pct_change().shift(-1); rets = rets.iloc[:-1]` | rets.shape 行数 = close.shape 行数 - 1 |

---

## 2 ｜ 架构：多池子-多窗口-多过滤标准

### 2-1 5 池子（snapshot 目录 → 代码名）
| 池 | 含义 | 当前快照下成分股数 | 是否最新日 | 对应 index_code |
|---|---|---|---|---|
| **hs300** | 沪深 300 | 300 | 是（2026-06-30） | 000300.SH |
| **zz500** | 中证 500 | 500 | 是（2026-06-30） | 000905.SH |
| **zz800** | 中证 800 | 800 | 是（2026-06-30） | 000906.SH |
| **zz1000** | 中证 1000 | 1000 | 是（2026-06-30） | 000852.SH |
| **a_sh** | 全 A 股 | 5525 | 是（2026-06-30） | 000985.SH |

**池子映射**（在代码里以字典形式传递名字）：
```python
UNIVERSES = {
    "hs300":  {"index_code": "000300.SH"},
    "zz500":  {"index_code": "000905.SH"},
    "zz800":  {"index_code": "000906.SH"},
    "zz1000": {"index_code": "000852.SH"},
    "a_sh":   {"index_code": "000985.SH"},
}
```

数据源已就位：`data_cache/market_data/snapshot/index_components/date=…/data.parquet`（137 个月末快照，PIT 可用）。

### 2-2 多时段窗口
| Window 名 | 起 | 止 | 备注 |
|---|---|---|---|
| **w6m** | 2026-01-05 | 2026-06-30 | 半年窗口 → 复用本次结果做对比基线 |
| **w1y** | 2025-01-05 | 2025-12-31 | 完整年度 |
| **w2y** | 2024-01-05 | 2026-01-03 | 跨 2 年，验证最近风格 |
| **w3y** | 2023-01-05 | 2026-01-03 | 跨 3 年，验证长期稳定性 |

宽度一致原则：4 个时间窗落在**同一个池子里冲突最小**（要求 3 窗都有同样的股票截面 season freq）。

### 2-3 3 层过滤
| 层 | 过滤条件 | 作用 |
|---|---|---|
| **L1 必过池子** | 在该池子内 `n_stocks / totalUni > 0.8` | 只有主力池内流通性稳定的才进一步算 IC |
| **L2 截面强度** | `abs(IC) >= 0.04 & p_value < 0.05` | 单项满足 |
| **L3 稳定性** | `abs(IC_decay) < 0.20 & coverage > 0.50` | 衰减过大或覆盖过低的因子扔掉 |
| **L4 FDR 严控** | 对该池 + 该窗口 1027 因子做 Benjamini-Hochberg 校正，`q_value < 0.1` 再进 | 降低 family-wise type I error |

### 2-4 Gate 新规
| 名 | 旧 | 新 | 理由 |
|---|---|---|---|
| **IC 绝对值** | abs(IC) ≥ 0.02 | abs(IC) ≥ 0.04 | 让 1027 因子里 top 400 留下 200 个有把握 |
| **IR 下限** | abs(IR) ≥ 0.3 | **依池子变化**：<br>HS300: IR ≥ 0.8<br>ZZ500: IR ≥ 0.7<br>ZZ800: IR ≥ 0.6<br>ZZ1000: IR ≥ 0.5<br>全 A : IR ≥ 0.4 | 池子越大 IR 难度越低，越小池才允许"精细射击" |
| **coverage** | ≥ 0.3 | ≥ 0.5 | 30% 以下股票在主力池内视为广播无意义 |
| **n_dates** | none | ≥ 40 | 半年 118 交易日但必须排掉 28 日以下样本 |
| **IC_decay** | none | > -0.20 | 衰减 -0.20 以上视为快速 decay |
| **FDR q-value** | none | < 0.10 | 多重比较控制 |

---

## 3 ｜ 主控脚本（v3.1）技术方案

### 3-1 新增 `scripts/full_scan_v3_1_multiverse.py`
**作用**：多池子 + 多时间窗口 + 多层过滤自动化执行。

**CLI 参数**：
```bash
# 1) 池子
--universe hs300 zz500 zz800 zz1000 a_sh
# 2) 时间窗
--windows w6m w1y w2y w3y
# 3) 最小 n_dates
--min-n-dates 40
# 4) 输出目录
--out-dir data_cache/temp/evaluation/full_scan_v3_multiverse_20260723
# 5) 并行进程
--workers 4
# 6) 详细日志
--verbose
```

**脚本架构骨架**：
```python
import concurrent.futures, itertools
from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval

UNIVERSES = {"hs300":"000300.SH", "zz500":"000905.SH", ...}
WINDOWS = {
    "w6m": ("2026-01-05","2026-06-30"),
    "w1y": ("2025-01-05","2025-12-31"),
    "w2y": ("2024-01-05","2026-01-03"),
    "w3y": ("2023-01-05","2026-01-03"),
}

# STEP-A 一次性读 1027 因子（避免 1027 次 cache.get 瓶颈）
cache = FactorCache()
all_names = [...]  # 1027 已去 meta
panels = cache.get_many(all_names, START, END)   # 关键：一次读全部

# STEP-B 多池×多窗并行
def run_period_universe(pool, window):
    start, end = WINDOWS[window]
    symbols = fetch_universe_components(UNIVERSES[pool], start, end)
    evaluator = FactorEval()
    fpanels = {k: v.loc[symbols] for k, v in panels.items()}
    rets = daily_returns(start, end).loc[symbols]
    ic_series = evaluator.ic(fpanels, rets)
    ic_summary = evaluator.ic_summary(ic_series)
    quality = evaluator.quality(fpanels)
    # 多层 gate 过滤
    passed = apply_gates(ic_summary, quality, pool)
    save_snapshot(passed, pool, window, result_queue)

with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as exe:
    for pool, window in itertools.product(universes, windows):
        exe.submit(run_period_universe, pool, window)
```

**输出目录结构**：
```
data_cache/temp/evaluation/full_scan_v3_multiverse_20260723/
├── manifests/
│   ├── manifest_hs300_w6m.json
│   ├── manifest_hs300_w1y.json
│   ...
├── results/
│   ├── hs300_w6m_results.csv
│   ├── hs300_w6m_ranking.md
│   ├── zz500_w6m_results.csv
│   ...
└── champions/
    ├── hs300_w6m_champions.json
    ├── full_champions_cross_universe.json   # 池间共识
```

### 3-2 对接现有 `analysis-v2` 命令
在 `analysis_v2/cli_commands/eval_cmds.py` 增加子命令：
```bash
analysis-v2 eval multiverse --universe hs300 zz500 zz800 --windows w6m w1y w2y w3y \
  --out-dir ~/my_full_multiverse --workers 8
```

预估时长：
- 1 个池 × 1 个窗口 ≈ 5 min（一次性 `cache.get_many` 1027 因子在 SSD 下 ~30s 扫盘）
- 5 池 × 4 窗口 = 20 任务，concurrent.futures 8 worker → 总耗时 ~50 min
- 比现行 23h 提速 **~30 倍**

---

## 4 ｜ 重跑前检查清单（元数据 + 数据）

### 4-1 检查 5 池子 snapshot 是否可用
```bash
for pool in hs300 zz500 zz800 zz1000 a_sh; do
  echo $pool $(ls data_cache/market_data/snapshot/index_components/date=2026-06-30/*.parquet | wc -l)
done
# 期待：每个池子 1 个 parquet 文件
```

**当前已验证**：`2026-06-30` snapshot 含 5 个 index_code：
- 000300.SH → 300 stocks
- 000905.SH → 500 stocks
- 000906.SH → 800 stocks
- 000852.SH → 1000 stocks
- 000985.SH → 3518 stocks（全 A 不含已退市）

### 4-2 检查 `consolidated_v3/2026/` 因子数
```bash
python3 -c "
import pyarrow.parquet as pq, glob
files = sorted(glob.glob('data_cache/factors/consolidated_v3/2026/factors_*.parquet'))
s = pq.read_schema(files[0])
meta = {'date','symbol','__fragment_index','__batch_index','__last_in_fragment','__filename'}
names = [c for c in s.names if c not in meta]
print(f'files={len(files)} factor_count={len(names)}')"
# 期待：files=135 factor_count=1027
```

**当前已验证**：135 个 parquet × 1027 factors（已确认 schema 一致）

### 4-3 因子库缺类问题（已知）
| 类 | 期望 | 实际 | 行动 |
|---|---|---|---|
| `talib_*` | 110 | 110 ✅ | 不动 |
| `prod_*`（生产因子） | 应有 | **0** ❌ | 后续补 |
| `qlib_alpha158_*` | 应有 | **0** ❌ | 后续补 |
| 估值 (pe/pb/ps/pcf/market_cap/dv) | 应有 | 仅 `pbratio` + `percentile_20/60` ❌ | 后续补 consolidated_v3 |
| 财报类 | 应有 40+ | 仅 `accrual` 等 46 个零散 | 后续补 |
| 资金流类 (north/fund_flow) | 应有 | 0 | 后续补 |
| 情绪类 (news/sent) | 应有 | 0 | 后续补 |

**优先级**：本期 v3.1 只用 `consolidated_v3` 跑；缺类问题排到 P2 补全后单独跑追加批次。

### 4-4 快速回归验证
```bash
# 测试 1：P1 与 P2 用同 FactorEval 后结果是否一致
python3 scripts/_full_eval_v3.py --start 2026-01-05 --end 2026-01-06
# 期待：P1 top30 与 P2 gate 一致性 > 80%

# 测试 2：能否扫 clean 1027 因子全集
analysis-v2 factor list --json | jq 'length'
# 期待：≥ 1027
```

---

## 5 ｜ 性能优化高阶清单（可选）

| 优化手段 | 变更点 | 性能提升 | 难度 |
|---|---|---|---|
| **批量读盘 zstd 预压缩** | 把 135 文件从普通 parquet → zstd 压缩 level 6 | 减 I/O 40% → 延迟从 0.27s 降到 0.1s | 中 |
| **Pandas → PyArrow Tables 零拷贝** | 在 `_load_date_parquet` 里用 `_pd.read_parquet(..., dtype_backend="pyarrow")` | 减少 dtype cast 30% | 低 |
| **按 chunk 写盘 Parquet** | 不合并 50 条 csv → Parquet 追加写 | 减合并/CSV 读盘 70% | 中 |
| **Dask DataFrame** | 在 `panels` 上用 `dd.from_pandas` 仅做 date×column 扩散性计算 | 并行 + 内存延迟调优法-25% | 高 |
| **Arrow Flight RPC 缓存** | 135 文件 Flight 服务端 cache 内存热点 1ms 返回 | 高 | 高 |
| **GPU IC** | `cupy/pylibcudf` 把 `spearmanr` 算到 GPU | 提速 10× | 高 |

**基准理论下限**（已实测）：
- `pq.read_table(1 文件)` = 0.23s
- `pq.read_table(1 文件, columns=[3列])` = 0.01s
- 一次性读 135 文件全集 IO ≈ 30s
- 现行 23h 是理论下限 21 倍 → 瓶颈是 Python-level IC + dtype 反复 cast，不是 IO

---

## 6 ｜ 风险与回退方案

### 6-1 风险矩阵
| ID | 风险描述 | 影响 | 缓解措施 | 激活条件 |
|---|---|---|---|---|
| **R-FC-01** | 频繁 listdir + schema 每 file 1.2 ms × 135 = 165 s /因子 | 单批 1027 因子直接 29 h | 用 `cache.get_many` 只调一次 schema | 1027 因子任务执行时长 > 4h |
| **R-ALPH-01** | 所有因子因窗口对齐失败都进大池子 | 结果全 A 池子 IR 偏低 | 加池子三选二（任两池子 score 一致才给） | `IR 门槛未命中时` |
| **R-FDR-01** | FDR 严控后 champion 太稀疏 | 策略无法组合 | ① 降 FDR 到 0.2；② FDR>0.2 但 IR>1.2 的标"风格 beta" 单独加池 | 3 池子交集 champion 数 < 10 |
| **R-IO-01** | workers 太多导致 SSD 卡顿 | 单进程 40h → 52h | 减 `--workers 4`；加 `--chunk-memory 512 MB` 钳制 | `iostat 1` 磁盘 util > 95% 持续 30s |

### 6-2 回退方案（0 代码改动）
| 触发条件 | 回退路径 | 做法 |
|---|---|---|
| **IC 评估不一致（P1 vs P2）** | 换旧版 `scripts/full_eval_v2.py` 再跑一次 | 完成校准 drift，对比差异 |
| **FDR 收紧后无 champion** | 转用 conditional IC 结果附表 | `analysis-v2 eval conditional-ic --start 2026-01-05 --end 2026-06-30`（已有 109 FDR 显著）作备选 |
| **池子交叉无结果** | 降池子到全 A→HS300→ZZ500 串行 | 分别做 w6m 60 min / 池子 |
| **consolidated_v3 缺口导致某大类无因子** | 调用 `scripts/factor/cross_build_v3.py` 生成补丁 | 生成新 parquet 补充 consolidated_v3，然后重跑 |

---

## 7 ｜ 执行时序表

| 任务 | 负责人 | 预估工时 | 可并行 | 里程碑 |
|---|---|---|---|---|
| Step0：确认数据完整性 | OP | 30 min | N/A | ✅ 已做（5 池 + 1027 因子确认） |
| Step1：代码微修（P0） | OP | 1.5 h | 不能 | 评估器统一 + 宏观黑名单 + NaN 兜底加严 |
| Step2：建立 5 池子映射工具类 | OP | 45 min | 可 | 加 `fetch_universe_components()` 单文件函数 |
| Step3：写 `full_scan_v3_1_multiverse.py` | OP | 3 h | 可 | 多池×多窗主控脚本 |
| Step4：集成 `analysis-v2 eval multiverse` CLI | OP | 1 h | 不能 | 子命令注册 |
| Step5：干跑（dry-run）一遍 | OP | 1.5 h | 可 | 单任务 1 池 1 窗跑通 |
| Step6：大跑生产（5 池 × 4 窗 × 1027 因子） | OP | 50 min | 可 | 8 worker 并发 |
| Step7：生成汇总报告 + champions registry | OP | 30 min | N/A | 跨池 consensus |

**总人工** ≈ 6.5h（不含大跑 50min）；**总机时** ≈ 50 min（比现行 23h 提速 ~30 倍）

---

## 8 ｜ 总结一句话

> 不做大改，先把 23h → <2h 性能优化 + 统一 P1/P2 IC 评估器 + 加 5 池子+4 时段 + 多层 gate，最终产出 8~12 个「非重复且跨 3 段窗口稳定」因子，直接进入组合实验。如果半年跑出来结果仍旧不理想，那需要从数据端、factor list 端再动手术。

---

## 附录 A ｜ 配置环境变量（可选）
```bash
# 写到 .env
export ANALYSIS_UNIVERSES="hs300 zz500 zz800 zz1000 all"
export ANALYSIS_CRITICAL_POOL="hs300"   # backup critical path
```

## 附录 B ｜ 复现命令
```bash
# 1) 验证 v3 修复后 4 项 quick check
uv run python3 scripts/_full_eval_v3.py --start 2026-01-05 --end 2026-01-06
# 2) 跑 multiverse 主控
uv run python3 scripts/full_scan_v3_1_multiverse.py \
  --universe hs300 zz500 zz800 zz1000 a_sh \
  --windows w6m w1y w2y w3y \
  --out-dir data_cache/temp/evaluation/full_scan_v3_multiverse_$(date +%Y%m%d) \
  --workers 8
# 3) 验证 champions consensus
ls data_cache/temp/evaluation/full_scan_v3_multiverse_*/champions/full_champions_cross_universe.json
```
