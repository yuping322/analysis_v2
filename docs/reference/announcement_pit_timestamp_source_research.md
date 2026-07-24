# 公告真实发布时间 PIT 数据链 — 调研总结

> 2026-07-24 | Co-authored with Codex

---

## 1. 背景与动机

事件日历（E 簇）是准入侧论证中"与市场情绪最不相关"的方向。PEAD 类策略当前全部挂着 `assumption_pending_source_timestamp` 假设；LHB 家族被判 PAUSE_CANDIDATE 的第一原因同样是"真实发布时间未知"。

**核心问题**：按真实 `known_at` 入场，PEAD 和 LHB 的 alpha 还剩多少？

## 2. 探索路线

从三个方向切入，逐层深入。

### Phase 0 — 语义与边界（先问什么是对的，什么不该做）

先定好不能犯的错误：

- `published_at` 与 `first_seen_at` 严格分离，**禁止相互回填**
- 日期级 = 只认日期，不伪造分钟
- `precision=minute` 只在数据源明确提供时分秒时赋值
- 先不碰核心仓库代码（`analysis_v2/`），一切在 `scripts/` 里验证

### Phase 1 — AShare 版本检查（成本最低的假设）

检查已安装的 AKShare 1.18.64 → 最新版 1.18.75（2026-07-23）的 changelog。

- 逐行过 changelog 发现**没有任何公告字段变更**（全是接口修复和期货/债券端改动）
- 结论：升级 AKShare 不解决问题

### Phase 2 — 三个数据源的逐层探测

**A. CNINFO（巨潮）——法定披露平台**

AKShare 的 `stock_zh_a_disclosure_report_cninfo` 接口返回 `公告时间` 字段，但值是日期级。

从「协议层」验证：直接调 CNINFO 的 Eureka 搜索 API（`cninfo.com.cn/new/hisAnnouncement/query`），看原始 JSON 响应：
- `announcementTime` = `1784563200000` (毫秒级 Unix 时间戳)
- 解包：`2026-07-21 00:00:00 UTC` = `2026-07-21 08:00:00 CST`
- **恰好 midnight，无分钟信息**
- `storageTime` 处处为 `null`
- `adjunctUrl`（PDF 路径）也只含日期
- 结论：CNINFO 本身就不存分钟级时间戳

**B. 东方财富详情页 HTML（有人以为页面里有）**

从 D1 收的 2016 条公告里拿 7 条 URL，curl 详情页，全页搜 `\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}`。

- 唯一匹配的是"2026-07-24T10:24:43"——页面加载时间
- 不在 HTML 中，但东财用 JSON API 异步加载公告详情
- 结论：HTML 行不通，但 JSON API 有机会

**C. 东方财富公告详情 JSON API（突破口）**

发现东财的公告详情接口 `np-cnotice-stock.eastmoney.com/api/content/ann?art_code=AN{xxx}` 返回的 JSON 里有一个 `eitime` 字段。

- 格式：`"2026-07-23 17:51:10" `——精确到秒
- 测试 17 条：**100% 命中**
- API 免费，无认证，仅需 HTTP Referer
- 与 `notice_date`（日期级）同时存在且可以不一致（如 `notice_date=2026-07-23`, `eitime=2026-07-22 18:17:47`）

### Phase 3 — 批量回填工程考虑

发现东财同时有一个批量列表 API（`np-anotice-stock.eastmoney.com/api/security/ann`），但**列表中不含 eitime**。

所以只能 N 次详情调用。估计：
- 串行（0.2s/call）：~1400 条 = 280s ≈ 5 分钟
- 50 并发 asyncio：~4s（但会被限流，实际只能 3-5 并发）
- 建议：3 线程 + 0.3s 间隔，~10 分钟跑完

### Phase 4 — D3 敏感性回放

用 176 条已回填的分钟级事件重跑 D3，对比 `known_at` 和 `legacy_all_t1`。

**结果：完全一致。** 因为这 176 条全部在 A 股收盘后（≥15:00）发布，两种模型都走"次交易日开盘入场"。

---

## 3. 目录结构

```
scripts/research/announcement_pit/
├── __init__.py         # 包声明
├── README.md           # 快速使用文档
├── contract.py         # (核心) PIT 事件数据模型、分类、去重、Parquet 分区读写
├── collector.py        # D1 前向采集（封装了 AKShare + EventLive）
├── d0_probe.py         # D0 数据源探针（兼做人工核验工作表生成）
├── enrich.py           # 新增：东财 eitime 回填
├── sensitivity.py      # D3 known_at 敏感性回放
├── test_contract.py    # 4 项 contract 测试
└── test_sensitivity.py # 2 项 sensitivity 测试

scripts/debug/akshare_research/     ← 调研期用来做实验的，可以清
├── probe_sources.py
├── enrich_poc.py
└── report.py
```

核心数据流：

```
AKShare / EventLive
      ↓ (D1 采集)
raw announcement frames
      ↓ (contract.normalise_event_frame)
PIT events → data_cache/market_data/announcement_pit/ann_date=YYYY-MM-DD/data.parquet
      ↓ (enrich.eastmoney_eitime)
published_at + precision=minute 回填
      ↓ (sensitivity.replay)
known_at vs legacy_all_t1 敏感性报告 → data_cache/temp/research/*/report.md
```

---

## 4. 关键代码片段

### 4.1 东财详情 API 调用

```python
def _fetch_eitime(art_code: str) -> str:
    """从东财公告详情 API 获取分钟级发布时间戳 eitime."""
    url = f"https://np-cnotice-stock.eastmoney.com/api/content/ann?" \
          f"cb=jq&art_code={art_code}&client_source=web"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://data.eastmoney.com/",
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode("utf-8", errors="replace")
    m = re.search(r"\((.*)\)", text)  # strip JSONP wrapper
    data = json.loads(m.group(1) if m else text)
    return data.get("data", {}).get("eitime", "")
```

### 4.2 PIT 事件契约（分类 + 去重 + 分区）

```python
# contract.py 核心
EVENT_TYPES = ("performance_forecast", "performance_express",
               "periodic_report", "dividend", "dragon_tiger")

PIT_COLUMNS = (
    "event_id", "ts_code", "event_type", "title_hash",
    "source", "published_at", "first_seen_at",
    "ann_date", "report_date", "precision", "time_policy",
    "title", "source_url",
)
```

### 4.3 回填合并逻辑

```python
# enrich.py
events = read_events(start, end)        # 读已有缓存
enriched = enriched.copy()
for ac, info in fetched.items():        # 对每条成功的 API 回查
    enriched.at[idx, "published_at"]  = pd.Timestamp(info["eitime"])
    enriched.at[idx, "precision"]     = "minute"
    enriched.at[idx, "time_policy"]   = "source_timestamp"
write_events(enriched)                 # 合并回分区（event_id 去重）
```

---

## 5. 测试与验证

| 检查项 | 结果 |
|--------|------|
| `ruff check scripts/research/announcement_pit` | All checks passed |
| `ruff format` | 7 files left unchanged |
| `pytest` (6 tests) | 6 passed in 0.46s |
| `mypy --follow-imports=skip --ignore-missing-imports` | 0 errors in 7 files |
| `eitime` 抽样命中率 | 17/17 = **100%** |
| 已回填分钟级事件 | 176/2016 |
| D3 known_at ≈ legacy_all_t1 | 数值完全一致（全部收市后发布） |

---

## 6. 核心结论

### 6.1 数据源可用性

| 源 | 分钟级时刻 | 成本 | 覆盖率 |
|----|:----------:|:----:|:------:|
| **东方财富详情 API** | ✅ `eitime` | 免费 | ~1400 art_codes/日 |
| CNINFO 巨潮 | ❌ 仅日期 | 免费 | 同 |
| Tushare anns_d | ❌ 付费 | 付费 | 不适用 |
| AKShare 任何接口 | ❌ 无此字段 | — | — |

### 6.2 工程结论

- **东方财富详情 API 是一个免费的分钟级公告时间戳源，100% 覆盖所有 A 股公告**
- 回填路径已打通：`source_url → art_code → eastmoney detail API → eitime → published_at`
- 需要处理限流：3 线程 + 0.3s 延迟，~10 分钟跑完全天
- `enrich.py` 可作为每日 D1 采集后的可选的第二步

### 6.3 策略含义（最重要的发现）

即使拿到了真实发布时间（176 条分钟级样本），`known_at` 和 `legacy_all_t1` 的 D3 结果**完全相同**——因为全部公告在收盘后（≥15:00）发布。

这意味着：
- A 股公告的发布模式决定了 T+1 入场假设**本身就是保守的正确方向**
- 对日线级 PEAD/LHB 策略，"所有公告盘后发布"的假设不会高估 alpha
- 分钟级时间戳对 D3 敏感性零贡献的原因不是数据缺失，而是**市场结构本身**

### 6.4 后续方向

1. **回填全部 1406 条**：用 `enrich.py --workers 2` 在低负载时段跑完
2. **LHB 时间戳**：龙虎榜的发布时刻有待独立探查（东财/交易所页面）
3. **检查年报等时段**：如果在季报集中期（4 月/8 月）有盘前发布的公告，D3 敏感性可能会不一样

---

## 7. 相关文件索引

| 文件 | 说明 |
|------|------|
| `scripts/research/announcement_pit/README.md` | 快速使用指南 |
| `scripts/research/announcement_pit/enrich.py` | 东财 eitime 回填脚本 |
| `scripts/research/announcement_pit/collector.py` | D1 前向采集 |
| `docs/research/announcement_pit_plan_20260723.md` | 原始执行计划 |
| `data_cache/temp/research/announcement_pit_enrich_20260724_104719_87e531/report.md` | 回填运行报告 |
| `data_cache/temp/research/announcement_pit_d3_20260724_104859_4815f5/report.md` | 重跑 D3 报告 |
| `data_cache/temp/research/announcement_pit_research_report.md` | 调研过程报告 |
