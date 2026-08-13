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
- **`data_quality` 的多源交叉对拍**（`compare`/`trust`/`validation`）：旧栈
  adapter 全部退役后，它的源发现扫的还是旧 `data/*_adapter.py`，目前发现
  不到新栈 `sources/` 的实现，功能处于失效状态。需要接线后恢复。
