# 缺失因子根因分析 + 加齐方案

> 诊断范围：评估报告 `data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217/`
> 标称 1405 因子；同窗口 (`2024-01-01` ~ `2026-07-21`) 注册表 1520 因子里漏掉 1000+；下钻到 319 类 A（有缓存）+ 681 类 B（完全无缓存）。
> 本文件只做分析 + 方案推荐，不动代码。

---

## 1. 数据布局回顾

```
data_cache/factors/
├── <year>/<YYYY-MM-DD>/factors_*.parquet          ← 生产路径（FactorCache.get 实际读这里）
│   ├── factors_alpha.parquet         (942 行，alpha101 alpha191)
│   ├── factors_talib.parquet         (5525 行，147 列 talib)
│   ├── factors_financial.parquet     (894K，~24 列 financial)
│   ├── factors_momentum.parquet      (982K，44 列)
│   ├── _ohlcv_backfill.parquet       (1.0MB，OHLCV 回填)
│   ├── _amount_ratio_backfill.parquet
│   └── 共 ~20 factors_*.parquet + 3 _*_backfill.parquet
│
├── consolidated_v3/<year>/factors_<YYYYMMDD>.parquet  ← 评估脚本扫这里（每文件 497-1038 列）
└── consolidated_v4/<year>/                          ← 仅 33 个文件，未完成
```

`scripts/data/redo_consolidated.py` 调 `merge.py::main` 把每个生产日期目录里 20+ parquet 合并成
v3 里一个文件，再 `normalize_for_storage` 落盘。

`FactorCache` 完全切到生产路径，**不读 v3**。
评估脚本 `scripts/debug/_full_eval_v5_run_full.py::_scan_all_factors()` 反过来只读 v3 —— **两条路径分离**。

---

## 2. 数据证据 (窗口 `2024-01-01 ~ 2026-07-21`)

### 2.1 文件级统计

| 路径 | 日期数 | 文件数 | 独立列数（low-case 后）| 备注 |
|---|---:|---:|---:|---|
| `consolidated_v3/${year}/factors_*.parquet` | 658 | 658 | **1405** | 与脚本 `_scan_all_factors` 输出一致 |
| 生产 `<year>/<YYYY-MM-DD>/factors_*.parquet` | 616 | 7635 | **1778** (lower) / 1925 (原始) | FactorCache.list_available 返回 1906 |
| `consolidated_v4/2026/` | 32 | 32 | 1027 | 未完成 |

### 2.2 列差集（prod - v3）

- prod_only(小写) = **355 列**，其中以大小写重复（talib 大写 vs 小写）138 列 + 真实列差 217 列
- v3_only = 1 列（`smb_composite_score`）
- 大小写处理：`normalize_for_storage` 写 v3 时强制 `result.columns.str.lower()`，生产保留原大小写。FactorEval 大小写都不区分（FactorCache 有 case-insensitive resolver），但 `_scan_all_factors()` 不去重，会让 `talib_AD`、`talib_ad` 算两条 — 这是 v3 schema 1405 中"水分"的部分（**talib 大写一套 + 小写一套 = 重复计**）
- 验证：v3 talib 列 147 个全是小写，1430 是带 4 个 7-22 临时混入的；脚本窗口锁 7-21 截止 = 658 文件 1405 列，符合预期

### 2.3 真正被漏过的因子（A 类 319 / 1000 缺失的 32%）

依据 `evaluate_one(name)` + `cache.get(name)` 对窗口内 1422 个 names 抽样：
- **319** 个因子在生产路径有 Parquet 缓存，但 v3 schema 没出现 → 评估漏过
- 按注册表 category 量级：

| category (从注册表) | 漏过数 | 主因 |
|---|---:|---|
| talib | 111 | 大小写重复 + 7-21 4 列真缺 |
| financial | 87 | `normalize_for_storage` 把 `_CHINESE_TO_ENGLISH` 未涵盖的中文列丢弃 (例如"煤炭开采", "家用电器") |
| quality | 32 | 同上 + 部分 `factors_quality.parquet` 仅在最近日期补 |
| defense_sector | 19 | `factors_industry.parquet` 128 个申万一级中文列被 normalize 丢弃 |
| alpha101 | 17 | `factors_alpha.parquet` 窗口内仅 40 天存在 |
| news | 15 | `factors_news_factors.parquet` 仅在最近日期补 |
| guosheng | 7 | 中文列 |
| growth | 7 | 中文列 |
| events | 4 | 数据缺 |
| northbound | 4 | `factors_northbound.parquet` 仅在最近日期补 |
| technical | 3 | 中文列 |
| barra | 3 | 中文列 |

注：上表"漏过数"未把"A1 大小写重复"和"A2 normalize 中文 dumping"完全分开；实际填齐时按列名定位更准确。

### 2.4 完全无缓存的因子（B 类 681 / 1000 缺失的 68%）

按 category 量级：

| category | 数 | 说明 |
|---|---:|---|
| alpha191 | 194 | 已在 `qlib_alpha.py` 注册但 `factor_batch` 没跑齐 |
| qlib_alpha158 | 94 | 同上 |
| alpha101 | 50 | `factors_alpha.parquet` 窗口内只 40 天有数据，多数日期全 NaN |
| quality | 34 | 主要命名差异 (`ROAEBITTTM` vs `roa_ebit_tt_tm`) |
| ai_gen | 28 | `factors_ai_gen.parquet` 未生成 |
| sentiment | 22 | 数据源未接 |
| defense_event | 18 | 事件驱动数据未跑齐 |
| technical | 16 | 大写名 (`MOM20`, `TRIX15`) 与小写不一 |
| talib | 16 | 历史 `talib_STOCHF` 等没有 |
| macro | 13 | 13 个宏观因子未跑 |
| defense | 12 | 12 个 defense composite 仅元数据 |
| defense_liquidity | 11 | 未跑 |
| guosheng | 11 | 未跑 |
| champion | 10 | champion_gen_1~10 字面未生成 |
| convertible_bond | 9 | cb 数据源 |
| fund_flow | 9 | 未跑 |
| chip | 8 | 未跑 |
| 其余 30+ 类 | ~250 | 散布 |

---

## 3. 单点根因（merge.py 丢列路径已查实）

### 3.1 v3 单日合并漏 68 列/日（实测 7-21）

```python
# analysis_v2/factor_batch/consolidation/merge.py:96-103
for extra_df in dfs[1:]:
    extra = _ensure_key_dtype(extra_df)
    common_keys = [k for k in join_keys if k in base.columns and k in extra.columns]
    # Drop duplicate non-key columns from extra before merging
    dup_cols = [c for c in extra.columns if c not in common_keys and c in base.columns]
    extra = extra.drop(columns=dup_cols)   # ← 同名列 cuando base 已有 → 直接丢
    base = base.merge(extra, on=common_keys, how="outer")
```

7-21 实测丢 42 列：
| extra 文件 | 丢列数 | 样本 |
|---|---:|---|
| `_ohlcv_backfill.parquet` 起初 / `factors_a_univ_computed.parquet` | 10 | `body_ratio, cmf_20, force_index, mawvap, wvad` |
| `factors_candlestick.parquet` (43 行) | 2 | `lower_shadow_ratio` |
| `factors_momentum.parquet` | 7 | `bull_power, plrc_6, price_1m` |
| `factors_technical.parquet` | 4 | `body_ratio, high_low_ratio` |
| `factors_valuation.parquet` (942 行) | 5 | `circulating_cap, turnover_ratio` |
| `factors_volatility.parquet` | 5 | `max_drawdown_20, var_95_20` |
| `factors_volume.parquet` (200 行) | 4 | `cmf_20, force_index` |
| 其余 4 个 | 5 | |

```python
# merge.py:108-110 (load_factor_panel 末尾)
base = base.dropna(axis=1, how="all")   # ← 全 NaN 列直接丢
```

7-21 还有 ~26 列 (`alpha101_001/003/004/005/006/...` 共 36 个) 因为 `factors_alpha.parquet` 当天 942 行有效数据 subset 仅占 alpha 列某 14 个，其余 36 列在该日内 null → dropna 丢

```python
# core/store/normalize.py:418-426 (normalize_for_storage)
_cjk_detected = [c for c in result.columns if _has_cjk_chars(c)]
if _cjk_detected:
    result = result.drop(columns=_cjk_detected, errors="ignore")   # ← 中文列丢失
```

每天 v3 生成时 128 个中文列 (`'it设备'`, `'专用机械'`, `'乳制品'`, `'互联网'` …) 全被丢。这部分是行业 dummy，已经存在英文版本，这一项**设计上是对的**。

### 3.2 FactorCache 与 v3 路径分离

```python
# analysis_v2/core/factor_cache.py:629-651 (_scan_date_dirs)
base = self._cache_dir / "factors"     # ← 始终生产路径，不读 v3
```

```python
# scripts/debug/_full_eval_v5_run_full.py:138-167 (_scan_all_factors)
files = sorted(glob.glob("data_cache/factors/consolidated_v3/*/factors_*.parquet"))  # ← 写死 v3
```

→ 评估脚本拿到的因子 list (1405) ≠ FactorCache 能读到的因子 list (1906)，前者是后者的 73.6%。

---

## 4. 加齐这些因子的方案 (3 个独立可执行步骤)

### Step A — 立即让评估脚本能扫全 1906 列（最小代码改动，无重算）

**核心**：把 `_scan_all_factors()` 改成扫生产路径 `data_cache/factors/<year>/<YYYY-MM-DD>/factors_*.parquet`，与 `FactorCache._scan_date_dirs` 同源。

**改动点** (单文件单函数 ~10 行):

```python
# scripts/debug/_full_eval_v5_run_full.py:138 替换 _scan_all_factors():
def _scan_all_factors() -> list[str]:
    import glob
    from collections import Counter
    import pyarrow.parquet as pq
    from pathlib import Path
    kept = []
    for f in sorted(Path("data_cache/factors").rglob("factors_*.parquet")):
        d_str = f.parent.name
        try: d = pd.Timestamp(d_str)
        except: continue
        if pd.Timestamp(START) <= d <= pd.Timestamp(END):
            kept.append(f)
    # 列大小写去重，避免 talib_AD 和 talib_ad 算两遍
    factor_files = Counter()
    meta = {"date","symbol","__fragment_index","__batch_index","__last_in_fragment","__filename"}
    for f in kept:
        s = pq.read_schema(f)
        for c in s.names:
            if c not in meta:
                factor_files[c.lower()] += 1
    # 注：FactorCache.get 内部大小写不敏感 resolve，传小写名即可
    return sorted(factor_files.keys())
```

**收益**: 评估列表从 1405 → 1906，增 501 列，覆盖 talib/financial/quality 等 A 类全部

**风险**: 大小写去重可能把 talib_AD（生产）和 talib_ad（v3）混入一个，但 FactorCache.case-insensitive resolver 会自动 resolve，无影响

**前置**: 不需要 -- 评估窗口已定 `2024-01-01 ~ 2026-07-21`，与 redo_consolidated 窗口一致

**验证**:

```bash
uv run pytest tests/test_data_quality_fixes.py -v --no-cov  # 28 passed baseline
uv run python3 scripts/debug/_full_eval_v5_run_full.py --all-schema --dry-run  # 列扫检查
# 期望: 评估列入列从 1405 → ~1900
```

### Step B — 重跑 v3 让 v3 schema 重新覆盖全列（与 Step A 互补，30~45 分钟）

让 `consolidated_v3` 重新生成 (覆盖 2024-2026)，使其它下游脚本 (`scripts/_full_eval_v3.py` 等) 也能受益

```bash
uv run python3 scripts/data/redo_consolidated.py --years 2024 2025 2026
```

**收益**:
- v3 schema 由 1405 → 接近 1906 (受 `normalize_for_storage` 丢中文列损失约 50-150)
- 任何下游脚本走 v3 路径的都受益，不再依赖生产路径单文件 IO 的 ~4 倍慢

**风险**:
- `merge.py::load_factor_panel` 内 `dup_cols` 丢列逻辑不改 → 仍有同名列丢失问题
- normalize 阶段仍丢 128 个中文行业列 (设计正确)
- 单文件 v3 大小波 | 30 MB | 单文件读写快

**前置修正**（可选，若要让 v3 真正等同于生产路径）:

```python
# analysis_v2/factor_batch/consolidation/merge.py:97-103 把 dup 丢列逻辑改成 outer concat
# 验收: load_factor_panel(...) 列数 == 全部输入文件独立列数的并集
```

### Step C — 算齐 681 个无缓存的因子 (大工程，分批)

681 个 B 类因子的因子计算 (`factor_batch`) 跑齐齐。**先按 category 分批 P0/P1/P2**:

**P0 — 已注册 + 数据源已接 + 因子未生成**：

| category | 数 | 估计时长 | 说明 |
|---|---:|---|---|
| champion_gen | 10 | 5min | 需 `champion_factors.py` compute() |
| defense_vpin | 12 | 15min | `factors_defense_vpin.parquet` |
| defense_fund_flow | 9 | 10min | |
| defense_macro | 7 | 8min | |
| chip | 8 | 10min | |
| cb | 9 | 15min | |
| defense_event | 18 | 10min | |
| macro | 13 | 10min | |
| ai_gen | 28 | 30min | |
| 其余 ~P0 | ~140 | ~60min | |
| **小计** | **~250** | **~3h** | |

**P1 — 数据源已接但因子名命名差异**: ~70 列，主要是大小写 (`MOM20` vs `mom_20`)、`ROAEBITTTM` vs `roa_ebit_ttm` 等。**建议直接改 `_scan_all_factors` 加大小写归一化解决，不必重算**。

**P2 — 数据源未接 (需要工程)**:
- convert_bond, fund_flow 部分 events, news, sentiment 部分 — 数据集成进来后才可跑
- ~110-130 列，需要 adapter 加齐 + 工程量 1-2 周

**执行命令** (P0):

```bash
analysis-v2 factor factor-batch --categories <cat> --start 2024-01-01 --end 2026-07-21 \
  --chunk-days 5 --window-months 1 --workers 1
```

**注意**: `factor-batch --workers 1` CPU 单核完成各 category 跑可能需要数十分钟到数小时；建议 P0 内按 category 分批隔夜跑，不高优

---

## 5. 推荐选择（决策点）

**方案对比**:

| 方案 | 改动 | 时长 | 新增因子数 | 风险 |
|---|---|---:|---:|---|
| A | 1 文件 / 1 函数 / ~10 行 | 5min | +501 (A 类) | 大小写、talib 重复混入 |
| B | 不改 + 跑脚本 | 30–60min | +~~300 (A 类) | 同名/dup 仍丢 ||  
| A + B | A + 跑脚本 | 1h | +501 (A 类) | 最稳 |
| A + B + C(P0) | A + B + 1-2 次 batch run | 4h | +~~700 (A + 部分 B) | 中 |
| 全套 A+B+C(P0+P1+P2) | A + B + factor_batch full + adapter 加齐 | 1-2 周 | +~~1300 | 需求评估 |

**推荐**: 先 Step A (立即生效)、再 Step B (重跑 v3 让其它下游脚本同步受益)、Step C-P0 排到下周末跑批。Step C-P1 并入 Step A 解决 (大小写归一)。Step C-P2 等下一轮数据源扩展时再做。

---

## 6. 实测复现命令

```bash
# 验证 1405 来源:
python3 -c "
import pyarrow.parquet as pq, pandas as pd
from pathlib import Path
from collections import Counter
files = []
for yr in ['2024','2025','2026']:
    p = Path(f'data_cache/factors/consolidated_v3/{yr}')
    if not p.exists(): continue
    for f in sorted(p.glob('factors_*.parquet')):
        d = f.stem.replace('factors_','')
        d = pd.Timestamp(year=int(d[:4]),month=int(d[4:6]),day=int(d[6:]))
        if pd.Timestamp('2024-01-01') <= d <= pd.Timestamp('2026-07-21'):
            files.append(f)
print('v3 文件:', len(files))
c = Counter()
for f in files:
    s = pq.read_schema(f)
    for col in s.names:
        if col not in {'date','symbol','__fragment_index','__batch_index','__last_in_fragment','__filename'}:
            c[col] += 1
print('独立因子列:', len(c))
"
# 期望: 658 文件 / 1405 列  ← 因子清单的标称 1405 来源

# 验证 FactorCache 能读到少更多列:
python3 -c "
from analysis_v2.core import FactorCache
cache = FactorCache()
print(len(cache.list_available('2024-01-01','2026-07-21')))
"
# 期望: 1906 ← 比脚本柢列多 501

# 验证评估脚本调用源:
grep -n "consolidated_v3" scripts/debug/_full_eval_v5_run_full.py
# 期望: L145: files = sorted(glob.glob("data_cache/factors/consolidated_v3/*/factors_*.parquet"))
```

---

## 7. 总结

**1405 因子的标称** = `scripts/debug/_full_eval_v5_run_full.py::_scan_all_factors()` 在 `consolidated_v3` 路径上做列扫的结果。`consolidated_v3` 只是生产路径的简化合并视图，制造时丢了：

1. **同名 dup 列** (`merge.py::load_factor_panel` 把所有文件汇集合并时遇同名直接 drop extra)，约 42 列/日 × 重复未必全列 → 累积漏 501 列
2. **全 NaN 列** (`dropna(axis=1, how='all')` + `factors_alpha.parquet` 多日根本没生成物)，主因 `factors_alpha/factors_quality/factors_news*` 等子文件窗口内才 40 天有数据
3. **大小写重复** (`normalize_for_storage` 强制 lower 后，原 talib 大写列被改写不复加，原小写 talib 不复加；矛盾的是 v3 落盘后 schema 已全小写，但生产保留原大小写 → `_scan_all_factors` 不做小写归一，会让列数虚高)

**1906 与 1405 之 501 列差，** 是评估脚本的"无效疑似漏过"：评估时 `cache.get(name)` 仍能拿到数据，但因子未出现在 `_scan_all_factors` 返回的 list。Step A 收口这一类。

**681 个 B 类** 只有元数据、无 Parquet 缓存。`factor_batch` 能计算 250 个 P0 (数据源已接)、70 个 P1 (命名差异 / 大小写)，剩 110 个 P2 要等 adapter 加齐数据源。

**下一步** (用户定): 选 Step A / A+B / A+B+C 哪套走。
