# 集合竞价数据管道——调研与实现总结

> **创建**: 2026-07-24 | **状态**: D0 完成，D1 已部署，等待前向样本积累
> **相关文档**:
>   - [调研方案](auction_minute_data_plan_20260723.md) — 原始方案与 kill 条件
>   - [D0 源能力实测](../scripts/auction_minute_data/D0_SOURCE_ASSESSMENT_20260724.md) — 逐源 go/no-go 表
>   - [管道 README](../scripts/auction_minute_data/README.md) — 运行手册
>   - [前置调研：CPV 日内 vs 代理对比](cpv_intraday_vs_proxy_comparison.md) — 5-min 实测基线

---

## 1. 背景：为什么需要这个管道

### 1.1 涨停生态策略的最大未验证假设

涨停生态类策略（首板低开、连板龙头、炸板反弹等 5 类）的入场决策**本质上发生在
集合竞价段**（09:15-09:25）。当前这些策略用日线 `open` 近似代替竞价开盘价，这是
执行层已知的最大未验证假设——准入侧 batch3 已将其标为最优先核实项。

核心问题："日线 open 代理"与"真实竞价开盘价"之间的差异有多大？这个差异会
如何影响回测中的入场判定和盈亏计算？

### 1.2 CPV 对比报告的教训

在此之前，`docs/research/cpv_intraday_vs_proxy_comparison.md` 已对 5 分钟
线做了第一次实测，涉及 65 只股票的 baostock 数据。结论是 5-min 真日内版 IC
近零，日线代理版反而有 OOS IC -0.11。

这条经验直接影响了本管道的价值定位：**管道的核心价值是执行真实性，不是日内 alpha**。
优先级排序是：竞价快照 >> 分钟线。

---

## 2. 探索过程（D0：数据源盘点）

### 2.1 候选数据源

调研覆盖 4 类候选源，逐源做 live probe：

| 候选源 | 类型 | 预期可用数据 |
|--------|------|-------------|
| **腾讯行情接口** (`qt.gtimg.cn`) | 实时爬取 | 全市场快照：现价/今开/昨收/成交量/涨跌停价 |
| **东方财富** (AKShare / 直连) | 爬取/API | 全市场快照；分钟历史 |
| **BaoStock** | 免费 API | 5 分钟线；不支持竞价 |
| **Tushare** (`stk_auction` / `stk_mins`) | 付费 API | 竞价明细；分钟线 |

### 2.2 2026-07-24 当天实况时间线

所有源在同一天（2026-07-24）做了 sequential 实测。以下是完整时间线，记录了
每一次尝试和结果：

| 时间 | 操作 | 结果 |
|------|------|------|
| 09:25:30 | **缺日** — 任务在 09:29 才启动，未伪造竞价快照 | 缺日（如实记录） |
| 09:30:30 | `AutoDataSource.get_market_spot`（EastMoney 路由） | 两次 8 秒路由超时 |
| 09:31:26 | EastMoney 适配器直调 | 返回空表，未写入分区 |
| 09:32:54 | 东方财富分页接口 `get_market_spot_em` | 两次连接被远端关闭 |
| 09:34 左右 | `eastmoney_fast` 并发 provider | 首个请求远端关闭 |
| 10:08 | **腾讯批量 provider live probe** | **成功**：500/批/12 线程，5513 行，0.46 秒 |
| 10:12 | `collect --provider tencent`（误写后删除） | 成功但 captured_at=10:12 与 auction_0925 语义不符，**已删除** |

关键观察：

- **东方财富**在 09:30-09:34 之间的所有尝试全部失败——路由超时、空表返回、
  远端关闭连接，没有一次成功。这确认了东方财富不可作为生产 provider。
- **腾讯接口**在 10:08 一次调用即成功，5513 行全 A 覆盖，耗时 0.46 秒。
- 10:12 的 `collect` 虽然返回了 5513 行 / 99.58% 覆盖率，但 `captured_at` 是
  10:12 而非 09:25:30——label 与实际采集时间不一致会污染 D3 重放语义，
  按照"缺日不伪造"原则，删除了已写入的分区文件。

### 2.3 逐源详细结论

#### 腾讯 `qt.gtimg.cn` — **GO**

- 单次批量请求 500 只股票 ≈ 0.08 秒；12 线程并发 ≤ 0.5 秒完成全 A 5513 只
- 返回字段覆盖：现价、昨收、今开、最高、最低、涨跌额/涨跌幅、
  成交量（手）、成交额（万元）、涨停价、跌停价、源时间戳
- 必需 `Referer: https://gu.qq.com/`，否则拒答
- 京市代码以 `bj` 前缀全部返回
- **结论**：满足前向采集生产门槛

#### 东方财富（全路径） — **NO-GO**

三路尝试全部失败：

1. **`AutoDataSource` 路由** — 两次 8 秒超时，没有返回数据
2. **EastMoney 适配器直调** — 返回空表（远端通但不返回数据）
3. **显式 `eastmoney_fast` 并发分页** — 4/5 线程被远端关闭连接

**结论**：东方财富作为生产源不可用。仅留作 mock 测试或退路探测。

#### BaoStock — **当前不可用**

连接 `www.baostock.com:10030` 失败。适配器明确不支持 `get_call_auction`。
网络/服务恢复后可单独复测。

#### Tushare `stk_auction` — **NO-GO（无权限）**

- 当前 token 返回无权限错误
- 分钟线接口出现频控/权限错误
- **结论**：升级付费方案前不可用

### 2.4 历史回补结论

| 数据 | 结论 | 证据 |
|------|------|------|
| 竞价历史回补 | **NO-GO** | 东方财富返回固定窗口 2026-05-26~07-23，不随请求日期变化 |
| 5 分钟线多年历史 | **NO-GO** | 同上，4/5 标的返回同一窗口；北交所无数据 |
| 5 分钟线近期窗口 | **条件 GO** | 4/5 返回 1970 行，需全市场覆盖率审计 >80% |

**一句话结论**：竞价历史**不可回补**，唯一路径是前向采集。

---

## 3. Go / No-Go 表

| 阶段 | 结论 | 说明 |
|------|------|------|
| 竞价前向采集工程 | **GO** | 采集器具备按时点、PIT 元数据、分区落盘、重试和告警能力 |
| 竞价前向采集运维 | **GO (via `tencent`)** | 腾讯批量接口 5513 行 / 0.46 秒 |
| 竞价前向采集运维 (东方财富) | **NO-GO** | 全部路径远端关闭 |
| 竞价历史回补 | **NO-GO** | 所有源不可用；唯一路径是付费源 |
| 5 分钟线多年回补 | **NO-GO** | 返回固定窗口，无历史深度 |
| 5 分钟线近期窗口 | **条件 GO** | 需覆盖率审计 >80% |
| BaoStock 5 分钟线 | **当前不可用** | 端口连接失败 |

---

## 4. 代码架构

### 4.1 文件布局

```
scripts/auction_minute_data/       ← 独立研究目录，不修改核心框架
├── pipeline.py                    ← D0 + D1：采集、探测、审计、preflight
├── execution_replay.py            ← D3：竞价 vs 日线误差重放
├── __init__.py
├── README.md                      ← 运行手册
├── D0_SOURCE_ASSESSMENT_20260724.md  ← D0 完整报告
├── com.example.analysis_v2.auction-0925.plist  ← launchd 09:25:30
├── com.example.analysis_v2.open-0930.plist     ← launchd 09:30:30
├── run_auction_0925.sh            ← 0925 shell 封装
├── run_open_0930.sh               ← 0930 shell 封装
├── setup-launchd.sh               ← launchd 安装/验证/删除
├── cron.example                   ← Linux 退路

tests/
└── test_auction_minute_pipeline.py  ← 18 个回归测试
```

### 4.2 `pipeline.py` — 核心采集与审计工具

6 个子命令，覆盖 D0 探测到 D1 采集的全流程：

| 子命令 | 用途 | 输出 |
|--------|------|------|
| `collect` | 采集一次全市场快照并落盘 | JSON 摘要，写入 `auction_snapshot/trade_date=YYYY-MM-DD/{label}.parquet` |
| `preflight` | 开盘前实时 readiness check | JSON：腾讯连通、磁盘可写、股票清单可读 |
| `probe` | 小样本探测所有数据源 | JSON：逐源/逐标的 `ok`/`no_data`/`error` |
| `history-probe` | 验证分钟接口实际历史窗口 | JSON：实际返回的日期范围 vs 请求日期 |
| `audit` | 静态源能力盘点（不联网） | JSON：各适配器注册状态 |
| `daily-check` | 扫描已采集分区质量 | result.json + report.md + manifest.json |

**关键函数**：

- `fetch_tencent_batch()` — 腾讯批量接口爬取，并发 12 线程，500/批
- `fetch_eastmoney_fast()` — 东方财富并发分页（仅备选）
- `normalize_snapshot()` — 列归一化、PIT 元数据注入、涨跌停推断
- `write_partition()` — 按 `trade_date={d}/{label}.parquet` 写入
- `collect_snapshot()` — 封装重试逻辑、空数据不回填
- `daily_check()` — 缺日/部分采集/完整覆盖三分类

**采集覆盖**：`--provider tencent` 为默认值，`--label` 区分 `auction_0925` 和 `open_0930`。

### 4.3 `execution_replay.py` — D3 执行假设复核

用真实竞价价与日线 open 代理做比较，输出四件套：

| 文件 | 内容 |
|------|------|
| `result.json` | 结构化指标：mean_return_error, median_absolute_error, p95 |
| `report.md` | 人读的《日线近似误差报告》 |
| `manifest.json` | 运行元数据 |
| `replay.parquet` | 逐行对比数据 |

对齐逻辑：竞价快照 × 日线 panel（通过 `FactorCache.load_market_panel` 加载）→
按 `symbol` + `trade_date` merge → 计算 `next_close / auction_price - 1`
vs `next_close / open - 1` 的收益差。

已有实测结果（2026-07-20 竞价价与 2026-07-21 收盘价对齐，50 行/17 只股票）：
平均误差 0.49%，中位数 0.48%，P95 0.57%。

### 4.4 部署组件

| 组件 | 用途 |
|------|------|
| `com.example.analysis_v2.auction-0925.plist` | macOS launchd 配置，交易日 09:25:30 触发 |
| `com.example.analysis_v2.open-0930.plist` | macOS launchd 配置，交易日 09:30:30 触发 |
| `run_auction_0925.sh` / `run_open_0930.sh` | shell 封装：preflight → collect，不通过写缺日 |
| `setup-launchd.sh` | 一键安装/验证/删除/查看日志 |
| `cron.example` | Linux 退路（仅整分触发，秒级不可靠） |

### 4.5 测试覆盖（18 个测试）

| 测试组 | 数量 | 覆盖 |
|--------|------|------|
| `normalize_snapshot` | 4 | PIT 元数据、空输入、列映射、涨跌停推断 |
| `summarize_probe` | 1 | 覆盖率计算 |
| `collect_snapshot` | 2 | 空数据重试、写入分区和覆盖率 |
| `probe_minute_history` | 1 | 实际日期范围 vs 请求日期 |
| `preflight` | 3 | 正常、不可写目标、腾讯失败 |
| `daily_check` | 3 | 完整/部分/缺失、空根目录、落盘产物 |
| `build_replay` | 2 | 单位合并、完整产物集 + `ok` 分支 |
| `fetch_tencent_batch` | 1 | 字段解析（含京市、涨跌停价） |
| `fetch_eastmoney_fast` | 1 | 市场代码映射 |

### 4.6 关键设计决策

#### 决策 1：缺日不伪造

如果 launchd 定时任务错过了 09:25/09:30 窗口（例如机器在休眠），该交易日
标记为"缺日"，**不补写**。shell 封装会在 preflight 不通过或非指定时点时
只写日志，不写分区文件。10:12 的误采集文件已被删除就是执行这个原则的实例。

#### 决策 2：PIT lineage 分离

前向采集写入 `lineage=forward_capture`，与历史回补数据（未来如果有）的 lineage
分开。这确保 known_at 无争议——`captured_at` 是采集时间戳，天然就是 PIT 数据。

#### 决策 3：腾讯 09:25 vs 09:30 字段语义区分

腾讯批量接口在 09:25 和 09:30 抓取时，`volume`/`amount`/`price` 三个字段的
含义不同：

| 字段 | 09:25（集合竞价撮合后） | 09:30（连续竞价 30s 后） |
|------|------------------------|--------------------------|
| `price` | 虚拟撮合价（开盘参考价） | 最新成交价（含 30s 连续竞价） |
| `open_price` | 仍是昨日收盘（尚未开盘） | 实际开盘价 |
| `volume` | 集合竞价累计量 | 竞价量 + 30s 连续竞价累计量 |
| `amount` | 同上累计金额 | 同上累计金额 |

因此 D3 重放必须分别处理 `auction_0925` 和 `open_0930` 两个 label，不能合并。

#### 决策 4：覆盖预期行数以 `all_symbols.txt` 为分母

采集成功时输出 `coverage = 实际行数 / all_symbols.txt 行数`。当前全 A 5513 只。
低于 95% 时 `daily-check` 报告 `below_threshold`。

---

## 5. 部署状态

### 5.1 验证清单（2026-07-24 10:36）

| 检查项 | 结果 |
|--------|------|
| ruff lint | All checks passed |
| pytest (18 tests) | 18/18 passed (0.51s) |
| `pipeline.py preflight` | ready=true, 腾讯 0.2s, 5513 symbols, writable |
| launchd auction-0925 | loaded |
| launchd open-0930 | loaded |
| `auction_snapshot/` 目录 | 存在，为空（无伪造数据） |

### 5.2 部署架构

```
macOS launchd
  │
  ├─ 09:25:30 → com.example.analysis_v2.auction-0925.plist
  │              └─ run_auction_0925.sh
  │                   ├─ pipeline.py preflight
  │                   └─ (if ready) pipeline.py collect --label auction_0925
  │
  └─ 09:30:30 → com.example.analysis_v2.open-0930.plist
                   └─ run_open_0930.sh
                        ├─ pipeline.py preflight
                        └─ (if ready) pipeline.py collect --label open_0930

输出: data_cache/market_data/auction_snapshot/trade_date=YYYY-MM-DD/
      ├─ auction_0925.parquet  (09:25 竞价快照)
      └─ open_0930.parquet     (09:30 开盘确认)
```

### 5.3 首个交易日 runbook（2026-07-27 周一）

```bash
# 08:30 — 开盘前健康检查
uv run python scripts/auction_minute_data/pipeline.py preflight

# 09:25:30 / 09:30:30 — launchd 自动触发（无需人工操作）

# 收盘后 — 验证今日落盘
uv run python -c "import pandas as pd; \
  print(pd.read_parquet('data_cache/market_data/auction_snapshot/trade_date=2026-07-27').shape)"
# 预期 (>=5000, 17+) — 17 列不变

# 查看采集日志
zsh scripts/auction_minute_data/setup-launchd.sh logs

# 检查覆盖率
uv run python scripts/auction_minute_data/pipeline.py daily-check
```

---

## 6. 结论与后续

### 6.1 核心结论

1. **竞价数据唯一可行路径是前向采集**。所有源的历史回补路径均已关闭，管道
   只能从 2026-07-27 起每天 09:25:30 向前积累。
2. **腾讯批量接口已投产**。全 A 5513 只，0.46 秒完成，字段覆盖竞价段所需
   全部信号（竞价价、竞价量、涨跌停价）。
3. **东方财富全线不可用**。09:30-09:34 之间的 4 次尝试全部失败，不应
   再浪费时间。
4. **管道的核心价值是执行真实性，不是日内 alpha**。这个定位已被 CPV 对比
   报告反复验证——不要扩大管道范围去挖日内因子。

### 6.2 推荐后续

| 时间 | 动作 | 目的 |
|------|------|------|
| **2026-07-27 周一** | 首个交易日采集 | 验证 launchd 正常工作 |
| **积累 ~20 天** | 运行 `execution_replay.py` | 看统计分布是否收敛 |
| **积累 60+ 天** | 正式 D3 报告 | 90%+ 覆盖率的统计结论 |
| **积累 60+ 天** | 评估是否注册正式架构表 | 如果 daily-check 95%+，考虑升级 |

### 6.3 kill 条件回顾

| 条件 | 状态 |
|------|------|
| 所有源竞价历史不可回补 + 自采受阻 | **未触发**（自采已通） |
| 分钟线覆盖率 < 80% | **已触发**（分钟线 NO-GO） |
| 采集运维成本超预期 | **未触发**（腾讯接口稳定且免费） |

### 6.4 诚实声明

1. 本管道的立项理由是执行真实性，不是日内 alpha。如果有人以"挖日内因子"
   为由要求扩大管道范围（例如增加 1 分钟线），应回到方案 §1 的价值表
   重新论证。
2. 免费源（腾讯行情接口）的长期稳定性天然不可承诺。如果接口改版或关闭，
   降级路径是评估付费源。
3. 前向自采数据与可能的未来回补数据是两个 lineage，混用会污染 PIT 属性。
   当前所有写入都带了 `lineage=forward_capture` 标记。
4. 一天就够看单只股票的误差，但统计显著的分布报告确实需要 60+ 个交易日。
   不要因为等不及就在样本不足时下结论。

---

> **附：可用命令速查**
>
> ```bash
> # 采集
> uv run python scripts/auction_minute_data/pipeline.py collect --date 2026-07-27 --label auction_0925 --provider tencent
> # 健康检查
> uv run python scripts/auction_minute_data/pipeline.py preflight
> # 覆盖率日报
> uv run python scripts/auction_minute_data/pipeline.py daily-check --end 2026-07-27
> # D3 误差重放
> uv run python scripts/auction_minute_data/execution_replay.py \
>   --auction-file data_cache/market_data/auction_snapshot/trade_date=2026-07-27/auction_0925.parquet \
>   --output data_cache/temp/research/auction_execution_replay_<run_id>
> # 运行测试
> uv run pytest tests/test_auction_minute_pipeline.py -v
> ```
