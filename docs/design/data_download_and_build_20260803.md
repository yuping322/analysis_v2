# 数据下载与建表：两个包的技术设计

> 状态：权威技术设计，尚未开发
> 日期：2026-08-03
> 取代：`data_download_view_stable_kernel_technical_design_20260802.md`
> 首批范围：Tushare、AKShare；`stock_daily`、`adj_factor`、`stock_valuation`

---

## 1. 要解决的问题

现有 `analysis_v2/data/` + `analysis_v2/data_download/` 约 6 万行，核心毛病有三个：

1. adapter 里把"远程调用 + 缓存读取 + fallback + 复权 + 派生计算"混在一个方法里，
   下载失败和缓存命中不可区分；
2. 字段映射散落在 adapter 内联 `field_map`、`normalizers.py`、`core/store/normalize.py`
   的别名表、`schemas/` 里，改一个字段要改好几处；
3. 映射写错时只能重新联网拉一遍。

这份设计只针对这三点，不重建读取层。

## 2. 范围与非目标

**做**：两个包。

```text
包 A  下载    Source → Raw 文件            无业务逻辑，不认识 schema
包 B  建表    Raw 文件 → data_cache 表文件  唯一字段映射所在地
```

**不做**（明确排除，不是"以后再说"）：

- 不建新的读取 API。新链写出的文件与现有 `data_cache/market_data` 布局一致，
  `StorageDataSource` / `panel_loader` / 因子代码零改动。
- 不做 FieldState 五态、字段级 provenance sidecar。
- 不做 catalog commit / snapshot_id / 多分区一致快照 / PIT 回放。
- 不做 kernel/extensions 分层、注册表发现、composition root。
- 不做 view/ingestion/compat 三向依赖治理——两个包只有一个方向的依赖：B → A（只读文件）。

代码量目标：两个包合计 1000 行以内。超出说明又在造框架。

## 3. 包 A：下载

```text
analysis_v2/data_download/raw/
├── sources/
│   ├── tushare.py       # 一个源一个文件
│   └── akshare.py
├── store.py             # 落 parquet + manifest
└── run.py               # download(source, table, start, end, symbols)
```

### 3.1 Source 的唯一契约

```python
def fetch(table: str, start: str, end: str, symbols: Sequence[str] | None) -> FetchResult
```

`FetchResult` 只有三个字段：

```python
@dataclass(frozen=True)
class FetchResult:
    data: pd.DataFrame | None      # 供应商原样返回，原字段名、原值、不改类型
    status: Literal["ok", "empty", "unsupported", "error"]
    detail: str = ""               # error 时的类别；脱敏，不含 token/header
```

允许：调用本源、分页、限频、重试。
禁止：读写 `data_cache/market_data`、字段重命名、单位换算、跨源合并、import 除 `core` 外的项目模块。

`unsupported` 表示这个源没有这张表——不需要能力注册表，调用一次就知道，且不计为故障。

### 3.2 Raw 落盘

```text
data_cache/raw/<source>/<table>/<start>_<end>/
├── data.parquet          # status == "ok" 时才有
└── manifest.json
```

`manifest.json` 固定七个字段：

```json
{
  "source": "tushare",
  "table": "stock_daily",
  "start": "2026-08-01",
  "end": "2026-08-01",
  "symbols": "all",
  "status": "ok",
  "rows": 5218,
  "fetched_at": "2026-08-01T18:03:11+08:00",
  "detail": ""
}
```

**为什么保留 status**：这一个字段就把"下过但供应商确实没数据"和"根本没下过"分开了，
是原方案 FieldState 五态想解决的主要问题，成本接近零，不需要任何 sidecar 文件。

Raw 不覆盖：同范围重下时目录加 `.r2`、`.r3` 后缀，旧证据保留。
Raw 只由包 B 读取，业务代码不读。

## 4. 包 B：建表

```text
analysis_v2/data_download/build/
├── bindings/
│   ├── tushare.py       # (source, table) → 字段映射 + 转换，全仓库唯一一处
│   └── akshare.py
└── run.py               # build(table, source, start, end)
```

### 4.1 Binding

```python
TUSHARE_STOCK_DAILY = Binding(
    source="tushare",
    table="stock_daily",
    field_map={
        "ts_code": "symbol",
        "trade_date": "date",
        "vol": "volume",
        "pct_chg": "change_pct",
    },
    converters={
        "date": tushare_date_to_iso,
        "volume": lots_to_shares,
    },
)
```

Canonical 字段规范继续用现有 `analysis_v2/schemas/`，**不重建第二套 TableContract**。
Binding 只负责 source 原生字段 → schema 字段。

新增字段：schema 加字段；能提供的 binding 加映射；其它 source 不动；重跑 build。

### 4.2 build 流程

```text
读 manifest（status != "ok" 直接跳过）
→ 读 data.parquet
→ 应用 field_map + converters
→ 复用 core.store.normalize.normalize_for_storage 做类型/主键规范化
→ 复用 StoreManager 写分区（已有分区级原子替换和 coalesce 合并）
```

不联网。不做跨源字段级 merge 引擎——`StoreManager` 现有的按主键 coalesce
（新值非空才覆盖）已经覆盖"A 源缺字段、B 源补上"这个唯一实际场景。
多源冲突不自动决胜：默认先写的源优先，冲突计数写进任务报告，人来看。

### 4.3 修错

| 错误 | 操作 |
|---|---|
| 字段映射 / 单位错 | 改 binding，重跑 `build`，**不联网** |
| 供应商修订了数据 | 重跑 `download` 生成新 revision，再 `build` |
| 表文件损坏 | 从 raw 重跑 `build` |

这是整套设计要买的最主要一样东西：映射错误不需要重新拉一遍历史数据。

## 5. 两个动词

```python
from analysis_v2.data_download import download, build

download(source="tushare", table="stock_daily", start="2026-08-01", end="2026-08-01")
build(table="stock_daily", source="tushare", start="2026-08-01", end="2026-08-01")
```

```bash
analysis-v2 data raw download tushare stock_daily --start 2026-08-01 --end 2026-08-01
analysis-v2 data raw build stock_daily --source tushare --start 2026-08-01 --end 2026-08-01
```

daily / backfill / repair / rematerialize 不是四个 API，只是这两个动词的参数组合：

| 老概念 | 实际是 |
|---|---|
| daily | `download` + `build`，range = 最近交易日 |
| backfill | 同上，range = 历史区间（按月切分，逐段可续跑） |
| repair | 同上，range = 有问题的区间 |
| rematerialize | 只跑 `build` |
| refresh_raw | 只跑 `download` |

现有 `analysis-v2 data sync ...` 全部保持不变，走旧链。新链在 `data raw` 子树下，
不同名换实现。

## 6. 双跑与切换

```text
新链写   data_cache/raw/ + data_cache/market_data_new/
比对     两边同表同分区：主键集合、行数、dtype、数值容差
切换     改 core/config.py 一个路径常量（需按仓库红线征得用户同意）
```

比对通过前不动 `market_data`。任何时刻只有一条链在写。

## 7. 已知的坑（来自 20260802 评审，仍然有效）

1. **AKShare `stock_daily` 内部有腾讯/新浪/东方财富 fallback**，不同上游的
   amount/turnover 精度不同。新 source 文件里必须按实际 endpoint 分别写 binding，
   不能沿用旧 adapter 的内部 fallback 再统一标成 `akshare`。
2. **复权口径**：`stock_daily` 存未复权 OHLCV，复权因子存独立的 `adj_factor` 表。
   不把 TS/AK 各自的复权结果混写进同一张表。qfq/hfq 由读取侧（现有 `panel_loader`）
   变换——这是现状，不需要新代码。
3. **AKShare 的 `stock_valuation` 历史覆盖未证实**。开工前先花半天调一次真实
   endpoint 确认历史范围和字段；只能给快照就登记 `unsupported`，不为凑齐"两表"硬上。
4. **`symbols="all"` 的完整性判断**需要交易日历和当日 universe。首批用显式 symbol
   列表做闭环；全市场 daily 切换前再说，不阻塞前面的工作。
5. **事件型 12 张表**继续按需拉取，不进 `download` 的例行范围。
6. manifest 和 fixture 里不得出现 token、请求头、供应商不可再分发的数据。

## 8. 顺序

```text
1. 包 A：Tushare 一个源 + stock_daily 一张表，跑通 fetch → raw 文件
2. 包 B：binding + build，跑通 raw → market_data_new 分区
3. 加 adj_factor、stock_valuation
4. AKShare capability spike，按真实能力加 source + binding
5. CLI 两个子命令
6. 一段历史区间双跑比对
7. 切路径常量
```

测试只需要三类，不需要十二类协议测试：

- `test_source_no_business_logic`：包 A 不 import `schemas`、不写 `market_data`
- `test_binding_roundtrip`：固定 raw fixture → build → 结果与 golden 一致
- `test_build_offline`：`build` 不发起任何网络调用

## 9. 不变量

1. 包 A 不认识 schema，不写 `market_data`；
2. 包 B 不联网；
3. 网络响应先落 Raw 文件；
4. `(source, table)` 的字段映射只有一处；
5. 映射错误通过重跑 build 修复，不重新联网；
6. Raw 不覆盖，重下产生 revision；
7. 双跑通过前不改默认入口，任何时刻只有一个写者。
