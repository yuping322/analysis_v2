# UnifiedEvaluator 整体逻辑审计 — 2026-08-06

> 范围：`analysis_v2/evaluation/reporting/unified.py`（813 行）及依赖
> （`unified_types.py` / `evaluation/gates/` / `core/panel.py` /
> `evaluation/statistics/quality_gate.py` / `ledger.py` / `cli_commands/evaluation.py`）。
> 方法：通读全链路 + 对 `stock_daily` 数据层实测验证。
> 结论：架构良好（插件化 Gate、裁决单点收敛、payload 取代 cache 魔法键），
> 但存在 **1 个已实证的数据腐败级 bug（P0）**、多个正确性风险与已知的 universe 语义空洞。

---

## P0 — 严重（数据读取错列，污染评估结果）

### BUG-34: `UnifiedEvaluator._load_close` 未处理三复权行 — 与已修复的 P0 同源复现

**文件**：`analysis_v2/evaluation/reporting/unified.py:484-557`（`_load_close`）

**背景**：`FactorCache.load_market_panel` 于 2026-07-25 修复了"每股 3 行
（`adjust = none/hfq/qfq`）"的 P0 数据腐败（`analysis_v2/core/factor_cache.py:634-646`，
按 `none > qfq > hfq` 优先级确定性去重）。

**现象**：`UnifiedEvaluator._load_close` 绕过 FactorCache **直接手扫 `stock_daily` parquet**，
且去重只用 `s[~s.index.duplicated(keep="last")]`，**完全没读 `adjust` 列**。对三复权
partition，`keep="last"` 选中哪个变体完全取决于 parquet 行序——实测选中 hfq。

**实测证据**（`date=2026-07-08` partition，确为 3 行/股，`adjust ∈ {none,qfq,hfq}`）：

| 去重方式 | median close | max close |
|---|---|---|
| `_load_close` 的 `keep="last"` | **8.20** | **2132.99** |
| `none>qfq>hfq` 优先级（正确） | 13.90 | 2132.99 |

受影响的日期窗口：**2026-05-28 ~ 07-20** 约 40 个 partition 均为三复权行
（实测 `2026-05-28 / 06-10 / 07-08 / 07-15 / 07-20` 全部 `rows/sym = 3`；
`2026-08-03` 起已单行，无 `adjust` 列）。

**影响链**：`_load_close` → `build_returns_panel` → close 面板出现 ×1000 尖刺 →
`returns_panel` 被污染 → IC（rank 不受影响）/ **spread / turnover / score / backtest 全被污染**。
`evaluate()` 与 `evaluate_batch()` 均走此路径。这是项目已知并修过、又在
`unified.py` 绕路复现的那个 bug（AGENTS.md 2026-07-25 变更历史第 8 项只修了
`factor_cache.py`，`unified.py` 是第二套独立实现）。

**附带的同源问题**（违反 AGENTS.md 数据访问规范，见 `docs/design/eval-pipeline-coherence-design.md` A5/E2）：
- `universe` 参数被完全忽略，只用于日志——`spec.universe="csi500"` 与 `"hs300"` 加载的数据相同
- 绕过 `data/` 层与 `core/config` 路径常量，手写 `pd.read_parquet` 遍历分区
- 只读 `parquet_files[0]`（`unified.py:513-518`），注释声称兼容 `data_0/data_1/data_N`，实际只取第一个文件，分片分区会静默丢数据

**建议修复**：`_load_close` 改为复用 `FactorCache.load_market_panel`（一次消除
三复权、universe、只读首文件、绕过数据层四个问题）；或至少补 `adjust` 优先级去重。
当前影响：未修复前在 2026-05-28 ~ 07-20 窗口跑统一评估的结果不可信。

---

## P1 — 高（正确性/可靠性风险）

### BUG-35: 多线程并发写报告文件竞态

**文件**：`unified.py:353`（`evaluate_batch` 的 `ThreadPoolExecutor(max_workers=8)`）
+ `unified.py:752-757`（`_generate_report`）。

**现象**：
1. `_generate_report` 用秒级时间戳 `datetime.now().strftime("%Y%m%d_%H%M%S")` +
   因子名拼文件名。同秒内多个因子并发完成 → 不同因子写入**同一个文件**互相覆盖；
   `_prune_old_unified_reports` 的 "keep 3" 也会在并发下误删。
2. `self._scorer` / `self._backtest_runner` 懒初始化非线程安全（两个线程可竞态创建，
   无害但属未定义行为）。

**建议**：文件名加 run_id/uuid 后缀；懒加载加锁或预初始化。

### BUG-36: `submit` 与 `evaluate-batch` 两条正式路径证据强度不一致

**文件**：`cli_commands/evaluation.py:149` vs `:537`。

**现象**：`evaluate-batch` 显式 `enabled_gates=["quality_gate","fdr","regime","calendar","dsr","pbo"]`
（6 个门），`submit`/`baseline`/`scan` 走 `UnifiedConfig.from_protocol()` 全部门（15 个 Gate）。
同一因子经两条"正式提交"路径得到的证书裁决不同。

**建议**：统一两处 gate 集合（如都从协议派生并共享默认 enabled 集合）。

### BUG-37: 行业面板单一快照引入 lookahead

**文件**：`unified.py:559-601`（`_load_neutralize_panels`）。

**现象**：industry 分类合并 root + 全部 `fetch_date=*` 快照后按 symbol
`drop_duplicates`（keep first），再用单一 dummy date（`2020-01-01`）代表**全历史**。
行业归属的时间漂移/重分类全部丢失，`neutralized_ic` Gate 的行业中性化含未来信息。

---

## P2 — 中（语义/健壮性问题）

### BUG-38: `horizon` / `periods` / 窗口口径三处不一致

**文件**：`unified.py:204`（`build_returns_panel(periods=self.config.periods)`）、
`gates/quality_gate.py:46`（`period=ctx.config.get("horizon", 5)`）、
`unified.py:425-455`（`quick_scan` 硬编码 `period=1` + 默认 3 个月窗口）。

**现象**：`spec.horizon`、`config.periods`、`quality_gate.ic.return_horizons` 由
`_sync_periods`（`unified_types.py:384-402`）强同步，但 `quick_scan` 独立走
`period=1` 且数据窗口默认近 3 个月，与 `evaluate()` 走协议 `window.total_start`
（2015 起）的窗口不一致——同一因子两条路径产出不同评分口径。

### BUG-39: ledger 写失败静默吞掉

**文件**：`unified.py:316-333`（`_record_to_ledger`）。

**现象**：`Ledger.append` 异常仅 `logger.warning`，`cert.ledger_hash` 保持 `None`；
`_cmd_submit`（`evaluation.py:543`）打印空 hash 仍返回 `0`——账本写失败与
"评估成功"无法区分。DSR 的 N 会再次系统性低估而不自知。

### BUG-40: `_cmd_submit` 把因子名当表达式传

**文件**：`cli_commands/evaluation.py:533`：`expression=args.factor`。

**现象**：`FactorSpec.resolve` 对已注册因子走缓存加载（OK），未注册因子会把
`"pb_ratio"` 之类当作表达式字符串求值，大概率报错或得出无意义面板。语义暧昧。

### 设计观察（非 bug，记录备查）

- Gate 异常在 `evaluate()` 循环内被捕获记为 `status="ERROR"`（`unified.py:244-254`），
  但 `_load_close` / `_load_neutralize_panels` 里大量裸 `except: continue`，失败完全无痕，排障困难。
- `_load_close` 错误日志写 `"FactorCache._load_close failed"`（`unified.py:554`），
  类名写错（应为 UnifiedEvaluator），复制粘贴遗留。
- `GateRegistry.register`（`gates/base.py:61-74`）：Gate 默认构造失败时用类名兜底注册，
  会让 `enabled_gates` 按 name 过滤失效（filter 用 `g.name`，兜底 key 是类名）。
- `evaluate_batch` 不传 `benchmark` 参数，批路径回测无基准。

---

## 修复优先级

1. **P0**：`_load_close` 改用 `FactorCache.load_market_panel`，或至少补 `adjust` 优先级去重。
2. **P1**：universe 真实过滤（接 PIT 成分股）。
3. **P1**：报告文件名加 uuid/因子名避免并发覆盖；懒加载加锁。
4. **P2**：统一 `submit`/`evaluate-batch` gate 集合；ledger 写失败上报非静默。

---

## 复现命令

```bash
# 验证三复权数据存在
uv run python -c "
import pandas as pd
from pathlib import Path
base = Path('data_cache/market_data/daily/stock_daily')
for t in ['2026-07-08', '2026-05-28']:
    df = pd.read_parquet(base / f'date={t}' / 'data.parquet')
    print(t, df['adjust'].value_counts(dropna=False).to_dict())
"

# 复现 _load_close 的 keep="last" 选中 hfq（与 factor_cache 优先级去重对比）
uv run python -c "
import pandas as pd
from pathlib import Path
f = Path('data_cache/market_data/daily/stock_daily/date=2026-07-08/data.parquet')
df = pd.read_parquet(f, columns=['symbol','close','adjust'])
df['symbol'] = df['symbol'].str.upper()
s = df.set_index('symbol')['close']
print('keep_last median:', s[~s.index.duplicated(keep='last')].median())
pri = df['adjust'].astype(str).str.lower().map({'none':0,'qfq':1,'hfq':2}).fillna(3)
df2 = df.assign(_r=pri).sort_values('_r', kind='stable').drop_duplicates('symbol', keep='first')
print('priority  median:', df2['close'].median())
"
```
