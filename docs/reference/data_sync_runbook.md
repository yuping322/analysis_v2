# data sync 本地跑数手册

面向"在自己机器上跑全量/增量数据同步"的操作手册。重点回答两件事：
**怎么跑**，以及**出问题时怎么判断是 IP / token / 代码**。

> 为什么强调 IP：Tushare 按 **单 token 最多 5 个 IP** 限制。在出口 IP 会
> 漂移的环境（云端沙箱、部分公司网络、移动网络切换）跑批量下载，一定会
> 打满并对**所有**端点返回 `您的IP数量超限，最大数量为5个！`。这不是代码
> 问题，也不是账号权限问题——**批量下载必须在固定出口 IP 的机器上跑**。

---

## 1. 跑之前

```bash
cp .env.example .env          # 首次
# 填 ANALYSIS_TUSHARE_TOKEN
uv sync
```

临时换 token 试一下，两种写法都可以（2026-08-13 起环境变量优先于 `.env`）：

```bash
ANALYSIS_TUSHARE_TOKEN=<新token> uv run analysis-v2 data sync ...   # 环境变量胜出
# 或直接改 .env
```

> 此前 `.env` 是用 `override=True` 加载的，会**反过来盖掉**显式导出的环境
> 变量——上面第一种写法静默无效，跑的还是 `.env` 里的旧值，报错却是
> "您的token不对"，极易误判成新 token 有问题。已修（`core/config.py`），
> 回归测试见 `tests/core/test_env_precedence.py`。

先确认 token 可用（不下载任何数据，只发一次探针请求）：

```bash
uv run python -c "
from analysis_v2.data.sources.tushare import TushareSource
TushareSource().validate_token(); print('token OK')
"
```

`data sync` 启动时也会自动跑这个探针，拿不到数据会直接拒绝本次同步而不是
跑出一堆"写入行数: 0"。

---

## 2. 常用命令

```bash
# 预览计划，不下载（强烈建议每次先跑）
uv run analysis-v2 data sync --tables stock_daily --start 2026-08-04 --end 2026-08-12 --dry-run

# 按表 + 日期范围
uv run analysis-v2 data sync --tables stock_daily --start 2026-08-04 --end 2026-08-12

# 按计划（daily / bulk / event / funds / news / static / concepts / all）
uv run analysis-v2 data sync daily

# 指定 symbols（分批下载见 §3）
uv run analysis-v2 data sync --tables stock_daily --symbols 000001.SZ,600000.SH --start ... --end ...
```

### 换源：`--source akshare`

Tushare 撞 IP 限制时的退路。25 张表两个源都支持，默认优先 tushare：

```bash
uv run analysis-v2 data sync daily --source akshare --start ... --end ...
```

akshare 不支持的表（`daily_basic`/`stock_valuation` 等）仍会回落到 tushare，
不会静默少同步。

### ⚠️ `--force` 的脚枪

`--force` 跳过增量判断，**从 `SyncSpec.start` 开始全量重拉**。
`data sync daily --force` 对 `stock_daily` 意味着 2020-01-01 至今 × 5848 只。
先用 `--dry-run` 看清 `dates=` 那一列再决定。

正常增量补数**不需要** `--force`（分批跳过的老 bug 已修，见 §3）。

---

## 3. 分批下载

全市场几千只通常要分批。**分批现在是安全的**：

```bash
uv run analysis-v2 data sync --tables stock_daily --symbols <批1> --start ... --end ...
uv run analysis-v2 data sync --tables stock_daily --symbols <批2> --start ... --end ...
```

> **历史 bug（2026-08-12 已修）**：此前判断"要不要跳过"只看分区里有没有
> 文件。第 1 批写完分区就非空了，**第 2 批往后会被整个跳过**——每批打印
> "写入 0 行"、退出码还是 0，实际数据从没拉过。现在指定了 symbols 时会
> 检查"这些 symbol 在不在分区里"。
> 回归测试：`tests/data_download/test_batch_skip_regression.py`

**验证分批是否正常**：跑两个不相交的小批次，第二批的"写入行数"必须 > 0。

---

## 4. 限频与节流

每次 API 调用之间默认间隔 **0.25 秒**（进程级、跨线程共享）。

```bash
# 太慢可以调快（秒）；设 0 关闭
ANALYSIS_TUSHARE_MIN_INTERVAL=0.15 uv run analysis-v2 data sync ...
```

调之前先确认没在撞限频。Tushare 常见档位是 **每分钟 500 次/接口**，
0.25s 间隔约合 240 次/分钟，留了一倍余量。

---

## 5. 出错怎么判断

看报错原文，对号入座：

| 报错关键字 | 是什么 | 怎么办 |
|---|---|---|
| `您的IP数量超限，最大数量为5个` | **环境**：出口 IP 漂移/超过 5 个 | 换固定 IP 的机器跑；不要重试 |
| `您的token不对` | **环境**：token 失效，或 IP 漂到未授权地址 | 检查 token；确认 IP 固定 |
| `没有接口访问权限` | **环境**：token 权限档位不含该端点 | 升级权限，或跳过该表 |
| `每日调取次数超过限制` | **环境**：日配额耗尽 | 明天再跑 |
| `每分钟最多访问该接口N次` | **限频**：会自动退避重试 | 调大 `ANALYSIS_TUSHARE_MIN_INTERVAL` |
| 网络超时 / 连接重置 | **瞬态**：会自动退避重试 | 一般不用管 |

前四类是 `is_environment_error()` 识别的**环境错误**：重试没有意义，程序会
**立即失败**并打印可操作提示，不会白白耗时间重试。

判断"是不是代码问题"的快速办法：**换 akshare 试同一张表**。akshare 不限
IP，如果它能出数而 Tushare 不能，基本就是 IP/token 问题。

```bash
uv run python -c "
from analysis_v2.data.sources.akshare import AKShareSinaSource
df = AKShareSinaSource().fetch('stock_daily','2026-08-03','2026-08-08',['000001.SZ'])
print(len(df)); print(df.head())
"
```

---

## 6. 本轮改动需要重点验证的地方

2026-08-12 改了取数策略，**只用假数据和小样本验证过**，真实全量跑请重点看：

### 6.1 `stock_valuation` / `daily_basic` 的 bulk 路径（最需要盯）

这两张表走同一个 `pro.daily_basic()` 端点。此前逐 symbol 拉（全市场一天
约 5850 次请求），现在改成**按交易日一次拉全市场**再按请求的 symbols 过滤
（请求数 = 天数，与 symbol 数无关）。

要确认的是：`trade_date=` 形态返回的**字段和逐 symbol 形态完全一致**。
验证办法——同一天、同一只股票，两条路径各拉一次比字段：

```bash
uv run python -c "
from analysis_v2.data.sources.tushare import TushareSource
from analysis_v2.data.sources._tushare_valuation import _VALUATION_FIELDS
pro = TushareSource()._ensure_pro()
a = pro.daily_basic(ts_code='000001.SZ', start_date='20260811', end_date='20260811', fields=_VALUATION_FIELDS)
b = pro.daily_basic(trade_date='20260811', fields=_VALUATION_FIELDS)
b = b[b['ts_code']=='000001.SZ']
print('逐symbol列:', sorted(a.columns)); print('bulk列  :', sorted(b.columns))
print('列一致:', sorted(a.columns)==sorted(b.columns))
print('值一致:', a.reset_index(drop=True).equals(b.reset_index(drop=True)))
"
```

两个 `True` 就说明 bulk 改动安全。

### 6.2 分批不再丢数据

见 §3 的验证办法。

### 6.3 `stock_info` 不再是 0 行

此前 `SyncSpec.symbols` 写成 `None`，导致每次同步写 0 行。已改成 `"all"`。

```bash
uv run analysis-v2 data sync --tables stock_info --dry-run   # symbols 应显示 5848 左右
```

---

## 7. 已知限制

- **`call_auction` / `stk_limit_price`**：两个源都没有实现（前者是 token
  权限不含 `stk_auction` 端点）。会被显式过滤掉，不会静默写空。
- **`concept_sentiment` / `industry_news_sentiment`**：不走远程源，是在已
  落盘的 news 数据之上二次计算的本地聚合表。
- **`data_quality` 的多源交叉对拍**（`compare`/`trust`/`validation`）：
  2026-08-13 已接回新栈（`data_quality/_new_stack_shim.py` 把
  `sources/` 的 `fetch(table, ...)` 包成旧 adapter 的 `get_xxx(symbol, ...)`
  形状），`available_sources()` 重新能看到 akshare/tushare。

  ```bash
  uv run python -c "
  from analysis_v2.data_quality.compare import compare_sources_cli
  compare_sources_cli(method='stock_daily', symbol='000001.SZ',
                      start_date='2026-08-03', end_date='2026-08-08')
  "
  ```

  注意方法名到表名的映射来自 `schemas` 契约层的 `provider_method` 声明，
  不是手写映射表——新增表不需要改这一层。

  akshare 侧没有实现的表（如 `valuation`）实际只有 tushare 一个源，此时
  会明确打印"无法比对 — 只有 1 个源出数"，**不会**再报"通过率 100%"
  （这个静默成功的 bug 同批修掉了，见下）。

---

## 8. 2026-08-13 批次修的两个静默成功

两个都属于"程序说一切正常，实际什么都没做"，比报错更难发现：

### 8.1 交叉对拍：只剩 1 个源时报"100% 一致"

`compare_sources()` 在可用源不足 2 个时直接返回空 summary，而
`pass_rate` 把"0 个检查项"当成 `1.0`、`failed_checks` 也是 0，于是 CLI
打印"通过率 100.00% (0/0)"和"✓ 所有数据完全一致"——**另一个源挂掉反而
让报告更好看**。

现在 `ComparisonSummary` 多了 `comparable` / `not_comparable_reason`，
无法比对时 `pass_rate` 是 `NaN`，CLI 打印"无法比对 — 只有 N 个源出数"。
解读报告时先看这一行。
回归测试：`tests/data_quality/test_new_stack_shim.py`

### 8.2 QA 报告写进了包目录

`data_quality/` 下 6 个模块各自算
`PROJECT_ROOT = Path(__file__).resolve().parent.parent`——对包内模块而言
那是 `analysis_v2/` 而不是仓库根，报告一直落在
`analysis_v2/data_cache/temp/validation/`（包目录里凭空多一个
`data_cache/`，且被 .gitignore 覆盖所以一直没人注意）。

已统一改用 `core/config.py::TEMP_VALIDATION_DIR`。如果你本地有
`analysis_v2/data_cache/` 这个目录，那是旧行为留下的，可以直接删。

---

## 9. akshare 全流程实跑记录（2026-08-14）

用 akshare 从零跑「下载 → 落盘 → 因子计算 → 回测」，记录**实测**的约束与结果。

### 9.1 这个环境的真实约束是 symbol 数，不是日期跨度

实测 akshare 逐 symbol 取数 **4.93 秒/只**（沙箱代理延迟）。推论：

| 范围 | 耗时（4 并发） |
|---|---|
| 单表全市场（5848 只） | ≈ 2 小时 |
| `daily` 计划 14 张表全市场 | ≥ 28 小时 |

所以「全量」要分两层看：

- **可真·全量**：`symbols=N/A` 或十几个的市场级/指数级表（宏观序列、
  `north_money`、`index_*`、`etf_list`、`concept_list`、`bond_yield` …）。
  实测 18 张表全量跑完只用了几分钟。
- **必须采样**：`symbols=5848` 的逐 symbol 表（`stock_daily`/`money_flow`/
  `dragon_tiger`/`stock_info` …）。

⚠️ `stock_info` 看着像"全市场快照"，实际 akshare 走
`ak.stock_profile_cninfo(symbol=...)`，**cninfo 接口必须逐 symbol**，
全市场同样是 8 小时量级。别把它当便宜表。

### 9.2 三个卡链路的问题（已修，见对应 commit）

1. `--source akshare` 曾被 Tushare token 探针**整批取消**——一次
   `--tables` 里只要有一张表回落 Tushare，其余全不跑。现在只跳过真正
   依赖 Tushare 的那几张。
2. 交易日历落后于行情时，因子管线抛 `IndexError: list index out of range`，
   完全看不出是数据缺口。现在明确报"日历最新只到 X，请先同步"。
3. `trading_calendar` 此前**只有 Tushare 实现**——一张门控表硬依赖 token。
   已补 akshare 实现（`ak.tool_trade_date_hist_sina()`）。

### 9.3 Small-universe guard：小样本不会污染正式因子缓存

10 只跑因子批算时，日志会刷：

```
Small-universe guard: factors_alpha.parquet does not exist and new df has
only 10 rows (< 1000). Redirecting write to _partial_factors_alpha_*.parquet
```

**这是刻意保护，不是错误**：小样本试跑不会覆盖全市场的正式因子文件。
代价是 `FactorCache.list_available()` 只认正式文件，小样本跑完它返回 0；
要验证结果直接读 `data_cache/factors/<年>/<日期>/_partial_*.parquet`。

### 9.4 回测在零成交时报告"成功"（已修，根因见 §10）

`backtest run --mode single` 在小universe 上会产出 `trades: 0`、
`total_return/sharpe/max_drawdown` 全 0 的 `summary.json`，**退出码 0**，
`data/` 目录为空，终端只显示 `Return: 0.00% Sharpe: 0.000`。

已核实**不是上游缺数**：同一批 symbol/日期，
`FactorAPI().get_factors(...)` 拿到 264 日 × 3 只、792 个非空因子值。
换成 10 只 + 连续覆盖的 2025 全年区间，结果依旧全 0。

也就是说：**回测一笔没成交，报告长得跟"跑完了，收益恰好为零"一模一样。**
这与本仓库其他几处已修的静默失败是同一类问题（见 §8）。

根因不在回测引擎，而在 `SessionDataSource` 的负缓存把价格读空了——
**已于 2026-08-14 修复**，完整分析见 §10。

### 9.5 一只票网络抖动，整批 8 只全丢（已修）

回补 40 只 HS300 成分股，拆 5 批 × 8 只顺序跑，**3 批直接是 0 ok**：

```
WARNING table=stock_daily: 一批（8 个 symbol）重试耗尽后仍失败:
    ('Connection aborted.', ConnectionResetError(104, 'Connection reset by peer'))
Sync complete: 0 ok, 1 fail
```

不是 8 只全都拉不到。`data/sources/` 里的逐 symbol 循环原本没有任何
per-symbol 兜底，而 `engine.py::download_and_write` 的编排是
**先整批 fetch 完再一次性 write**——循环里任意一次抛异常，前面已经成功
取到的 symbol 全部作废；`production.py::_call_with_retry` 的重试还是
**整批重来**，把成功过的重新拉一遍，再撞一次就全丢。

按本环境实测 4.9s/symbol、默认 `batch_size=500` 算，**倒数第二只报错等于丢掉
40 分钟的成功请求**。这也让 `production.py` 那句「部分 symbol 失败不影响整体」
在 symbol 粒度上并不成立——它只在**批**粒度成立。

修复：`data/_error.py::collect_per_symbol()` 把粒度补齐到 symbol，
`data/sources/` 下 25 处循环全部改用它。部分失败保留成功的部分并打 WARNING
列出失败的 symbol；全部失败才抛第一个异常（保住上层 `is_retryable()` 分类）。

**看日志时注意**：出现
`table=X: N/M 个 symbol 取数失败，本批数据不完整` 说明这批**落盘了但不全**，
需要对失败的 symbol 补跑——不要因为 `Sync complete: 1 ok` 就当成完整。

---

## 10. 回测「全 0 成功」的根因：SessionDataSource 负缓存（已修）

§9.4 记的未解决项已定位并修复（2026-08-14）。

### 复现

最初以为要先调 `get_factors` 才能触发，其实**不需要**——最小复现是
**两次完全相同的连续调用**，中间什么都不做：

```
第 1 次 get_stock_daily('000001.SZ', 2025-01-01 ~ 2025-12-31) -> 261 行
第 2 次 完全相同的调用                                        -> 0 行
```

同一个 `SessionDataSource` 实例（`id` 相同），此后永远是 0。`get_factors`
只是碰巧在中间也调了一次取数，把它误当成了触发条件。

`backtest run` 的顺序正是「先取一轮数据，再循环 `get_stock_daily` 拿收盘价」。
于是**因子有值、价格全空** → 无量可交易 → `trades: 0` → 所有指标 0.00%。

### 机制

`session_cache.py::_find_daily_in_cache` 的 docstring 写明：

> Returns empty DataFrame for symbols known to have no data
> (prevents repeated reload loops).

这是**刻意的负缓存**，防止"查不到 → 重载 → 还是查不到 → 再重载"的死循环。
配合 `get_stock_daily` 里这段：

```python
cached = self._find_daily_in_cache(sym_str, adj_key)
if cached is not None:
    if cached.empty:
        return cached          # ← 命中空表直接返回，不重载
```

注意**不对称**：缓存**未命中**会走 `_reload_daily_for_symbol` 自愈；
缓存**命中一张空表**反而不会——一旦某个 symbol 被错误地记成"无数据"，
这个 session 里它就永远是空的。

实测 `000001.sz` 的 `qfq` 条目就是一张 0 行空表，而库里该标的 2025 年
有 261 行 qfq 数据。也就是说这条负缓存**记错了**。

### 真正的机制（2026-08-14 二次排查查清）

关键在于 `get_stock_daily` **底下还有第三层**：DuckDB 缓存查不到时，会落到
`self._ds.get_stock_daily(...)`（底层 `View`，直接读 parquet）兜底。
第一次调用出的 261 行**正是这一层给的**，不是 DuckDB 给的。

一次调用的完整时序：

| 步骤 | 发生了什么 |
|---|---|
| 1 | `_find_daily_in_cache` 返回 `None`（缓存里没条目） |
| 2 | `_reload_daily_for_symbol` → `_preload_daily` 的 seed 循环执行 `self._daily.setdefault(sym, {"qfq": pd.DataFrame()})`，**先写一条空 qfq 占位** |
| 3 | DuckDB 那一路没查到东西，占位的空表原样留着 |
| 4 | 控制流落到底层 `View` 兜底 → 读 parquet → **261 行**，正常返回 |
| 5 | 但第 2 步那条**空 qfq 还在缓存里** |

第二次调用在第 1 步就命中了那条空表，原来的 `return cached` 直接返回，
**把第 4 步的底层兜底整个跳过了**。此后这个 session 里该 symbol 永远是 0 行。

之前一轮排查方向错了：试过"命中空表就重试一次重载"和"先 `_pop_daily_variants()`
逐出再重载"，都没用——因为重载（DuckDB 那一路）本来就查不到东西，
**能出数的从来是底层 View**。那两处尝试性改动已回退，不留不起作用的代码。

### 修复

`session_cache.py::get_stock_daily`，只保留负缓存该做的那一半：

```python
cached_empty_guard = cached is not None and cached.empty

if cached is not None and not cached.empty:
    ...  # 有数据，切片后返回
# 空表守卫命中时跳过重载（防 DuckDB 重载风暴），但**不 return**——
# 继续往下走到底层 View 兜底
reloaded = None
if not cached_empty_guard:
    self._reload_daily_for_symbol(symbol)
    reloaded = self._find_daily_in_cache(sym_str, adj_key)
```

负缓存原本要防的是"查不到就反复重载"的 DuckDB 风暴，不该顺带把已经证明
走得通的底层读取也堵死。

**影响面不止回测**：任何"先取一次、后面再取"的调用序列都会在第二次拿到空数据。
`backtest run` 的全 0 报告只是最显眼的那个受害者。

### 现状

- ✅ **根因已修**。回归测试 `tests/data/test_session_cache_empty_guard.py`，
  锁住"连续三次相同调用行数一致"。实测 261 / 261 / 261。
- ✅ **端到端验证**：同一条命令，修复前 `trades: 0`、全部指标 0.00%；
  修复后 `trades=73, total_return=+1.54%, sharpe=-1.43, win_rate=54.8%`，
  并正常产出 5 张图表。
- ✅ **「不静默」护栏保留**：五个回测模式（single/batch/compare/walkforward/
  compare-cmd）统一加了 `_ohlcv_is_unusable()` 护栏。取不到价格时打印
  可操作报错并 **退出码 1**，不再产出全 0 报告。
  回归测试 `tests/test_backtest_no_silent_zero.py`，含一条 AST 门禁：
  `ohlcv` 赋值点数必须等于护栏调用点数（防止以后新增模式又漏一处）。
  根因修掉之后这层护栏依然要留着——它挡的是"取不到价格"这个大类，
  负缓存只是其中一种成因。

### 看到全 0 时怎么办

1. 先看 `summary.json` 的 `trades` 字段。`trades: 0` 表示没有任何交易发生，
   那些 0 **不是收益率**。
2. 现在这种情况会直接报错退出，不会再走到写 summary 这一步。
3. 排除本节这个负缓存 bug 之后，剩下的常见成因是**真的没数据**：
   先用 `analysis-v2 data sync --tables stock_daily --symbols ...` 确认
   标的在请求区间内确实有行情。

---

## 11. 清缓存 + 用真实行情重算：一次性挖出六个缺陷（2026-08-14）

把 `data_cache/factors/` 清空、用真实行情从头重算，过程中连续暴露出六个
问题。**这些都不是重算引入的，是重算把长期存在的问题照出来了**——共同点是
它们都被降级成一行日志或一个"看起来正常"的返回值，跑测试发现不了。

### 11.1 被清掉的那份缓存有多坏

| 指标 | 清掉的旧缓存 | 重算后 |
|---|---|---|
| 日期数 | 120（含 `2025-01-01` 元旦） | 243（`2025-01-02` 起，= 2025 真实交易日数）|
| symbol 覆盖 | **4 / 1992（0.2%）** | 31 / 31（100%）|
| 相邻交易日取值不变 | 88% ~ **100%** | **0%** |

首日从元旦变成 01-02，是 §11.4 那个交易日历修复的直接体现。

### 11.2 健康检查自己是坏的

拿现成的 `factor monitor` 去验那份坏缓存，它说 **`All 25 cached factors look
healthy`**。

分母取错了：`FactorCache.get()` 返回的是 date × symbol 透视面板，全 NaN 的
symbol 根本进不了面板，`panel.isna()/panel.size` 恒等于 0——这个检查在结构上
就不可能看见"1988 只没数据"。而且完全没有"值随时间变不变"这一项。

修法：`FactorCache.symbol_universe()` 当诚实分母 + 覆盖率/NaN/冻结比三项检查
+ 有问题退出码 1。

**另一半**：缓存里一个正式文件都没有时，它会说 `All 0 cached factors look
healthy` 并返回 0——空集上的全称命题恒真。现在空集单独成一条路径并返回 1。

### 11.3 `_partial_*` 会让下游误判成"上游缺数据"

小样本批算（行数 < 阈值）被 small-universe guard 重定向成
`_partial_factors_*.parquet`（刻意保护，见 §9.3），而 `FactorCache` 只认正式的
`factors_*.parquet`。后果是刚算完 243 个交易日 × 66 个因子，
`eval diagnose` 报 `root_cause: data` + 建议"跑 data sync backfill"——方向全错。

`partial_cache_hint()` 现在会在这种情形下明确说明原因，`factor monitor` 和
`eval diagnose` 共用。

### 11.4 `get_trading_calendar` 返回周末和节假日

```
>>> ds.get_trading_calendar("2026-01-01", "2026-01-31")
31 个日期，含 9 个周末 + 元旦
```

它把表里每一行的 `date` 都返回，**完全不看 `is_trading_day` 这一列**——而两个源
都老老实实写了它（tushare `is_open == 1`，akshare 按新浪开市日列表补齐）。
写的人写对了，读的人没读。

这是 Layer 0 原语，十几个调用点直接把返回值当交易日用。修完同一区间返回
20 个交易日、零周末。

### 11.5 同一天重复同步同一张表会炸

```
$ analysis-v2 data sync --tables trading_calendar --force   # 当天第二次
ValueError: You are trying to merge on datetime64[us] and str columns
for key 'fetch_date'
```

fetcher 把日期列写成 `.strftime()` 字符串，落盘读回来是 datetime64。
`manager.py` 里本来有一行修复，但**只对齐了名字恰好叫 `date` 的那一列**，
而这张表主键是 `["date", "fetch_date"]`。凡是拿 date 型列做主键的表，
当天重跑第二次都会踩。已抽成 `_align_pk_dtypes()` 按 schema 逐列对齐。

### 11.6 两个因子从来没产出过值

- **15 个因子**调用 `ctx.daily_sorted("close")`，而 `daily_sorted`
  **全仓库没有定义过**。正确写法同仓库里就有（`equity_issuance.py` 用
  `ctx.close`）。
- **`atr_6_norm`** 调 `require_columns(df, ["high","low","close"])`，而签名是
  `*required: str`——传列表让 `col.lower()` 作用在 list 上直接抛。
  其余 100+ 处调用都是对的，只有这一处。

两者都被 batch 降级成一行 `ERROR ... FAILED` + 计入 bad_factors 继续跑，
所以长期没人发现。各加了一条 AST 门禁（`tests/factors/
test_panel_ctx_attrs_exist.py`、`test_require_columns_varargs.py`）。

### 11.7 批算空转仍返回 0

日志里明明白白 `ERROR 行情里有 261 个日期…但都不在交易日历里`，
`factor factor-batch` 的退出码却是 0——汇总只把"内存不足被跳过"算作失败，
跑完但 `status == "error"` 的窗口照样计入成功。已修。

### 这一节的通用教训

六个里有五个的表现形式是**"成功"**：`look healthy`、`rc=0`、
`root_cause: data`、一行 ERROR 日志然后继续跑。跑测试全绿，跑 CLI 退出码 0。
只有真的拿真实数据从头跑一遍、并且**逐个核对产出的数值**，才会露出来。

清缓存重算之所以值得做，不是因为缓存占地方，是因为它是唯一能同时检验
「取数 → 算因子 → 落盘 → 读回 → 回测」整条链路的手段。
