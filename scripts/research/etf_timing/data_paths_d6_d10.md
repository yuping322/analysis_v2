# D6 / D10 数据补全 — 规范路径指南 (2026-07-23)

> Phase 5 重构说明: 之前写的 3 个 ETL 脚本 (`etl_d6_dragon_tiger.py`,
> `etl_d10_etf_nav.py`, `etl_d10_fund_share.py`) 直接调 `tushare.pro_api(token)`,
> 绕过了框架的 router / event_live / data sync 抽象层, 不符合 ADR-0004 (策略层统一)
> 的精神, 也复用了已存在的接口。
>
> 本文档列出**规范路径**, 直接使用既有管道, 无需任何 ETL 脚本。
>
> **P6-B1 更新 (2026-08-07)**: `analysis_v2/data/router.py`（`AutoDataSource`）
> 已物理删除，下文示例中的 `AutoDataSource` 统一替换为
> `DataSourceContext.get_data_source()`（`analysis_v2.core.data_context`），
> 语义等价（均返回当前生效的默认数据源）。

---

## D6 — 龙虎榜 (`dragon_tiger`)

### 已有 cache 现状

- `data_cache/market_data/daily/dragon_tiger/`: 903 dates (2021-07-21 ~ 2026-07-15)
- 缺口: 398 weekdays (主要在 2021-2023)
- 增量按需拉取即可, 不需要 backfill 全量

### 规范路径 1: CLI 单日拉取

```bash
# 拉单日 (默认纯内存, 不落盘)
analysis-v2 data event dragon_tiger --date 2026-07-08

# 拉单日 + 落本地 cache
analysis-v2 data event dragon_tiger --date 2026-07-08 --write-cache
```

### 规范路径 2: 程序化 (Python)

```python
from analysis_v2.data.event_live import fetch

# 单日内存拉取
df = fetch("dragon_tiger", date="2026-07-08")

# 单日落本地 cache (标准 Parquet 路径: market_data/daily/dragon_tiger/date=YYYY-MM-DD/)
df = fetch("dragon_tiger", date="2026-07-08", write_cache=True)

# 通过 DataSourceContext 默认数据源也可调用 (无需 token)
from analysis_v2.core.data_context import DataSourceContext
src = DataSourceContext.get_data_source()
df = src.get_dragon_tiger_list(trade_date="2026-07-15")
```

### Backfill 缺口 (2021-2023)

```python
"""回填 dragon_tiger 缺口日期 (走 event_live, 不直调 tushare)."""
from datetime import datetime, timedelta
from analysis_v2.data.event_live import fetch

CACHE = Path("data_cache/market_data/daily/dragon_tiger")
START, END = "2021-07-21", "2024-12-31"

existing = {d.name.split("=")[1] for d in CACHE.iterdir()
            if d.is_dir() and d.name.startswith("date=")}

cur = datetime.strptime(START, "%Y-%m-%d")
end = datetime.strptime(END, "%Y-%m-%d")
while cur <= end:
    if cur.weekday() < 5:
        ds = cur.strftime("%Y-%m-%d")
        if ds not in existing:
            try:
                fetch("dragon_tiger", date=ds, write_cache=True)
            except Exception as e:
                print(f"{ds}: {e}")
    cur += timedelta(days=1)
```

---

## D10 — ETF NAV (`fund_nav`)

### 已有 cache 现状

- `data_cache/market_data/daily/fund_nav/`: 84 dates (2026-04-01 ~ 2026-07-21)
- 历史缺失严重 (2020-2025 全空)
- `data sync daily` 计划已包含 `fund_nav` (cli_commands/data.py:1231)

### 规范路径 1: data sync daily (推荐 — 批量补历史)

```bash
# 拉全部 27 只 ETF 的 NAV 历史
analysis-v2 data sync daily --start 2020-01-01 --end 2026-07-22

# 仅拉 fund_nav 相关表
# (daily 计划包含 etf_hist / fund_nav / fund_portfolio / convert_bond_hist)
```

### 规范路径 2: data sync event (新选项, 含 fund_nav)

```bash
# event 计划包含 fund_nav (cli_commands/data.py:1367)
analysis-v2 data sync event --start 2020-01-01 --end 2026-07-22
```

### 规范路径 3: 程序化 (Python)

```python
from analysis_v2.core.data_context import DataSourceContext

src = DataSourceContext.get_data_source()
df = src.get_fund_nav("510300.SH", "2020-01-01", "2026-07-22")
print(df.shape)  # (1587, 9)
```

---

## D10 — ETF 申赎 (`fund_share`)

> **新增 (2026-07-23)**: `fund_share` 之前未在 AutoDataSource 暴露, 本轮在
> `analysis_v2/data/router.py` 注册 `get_fund_share` (复用 `TushareDataSource.get_fund_share`,
> 见 `tushare_adapter.py:1954`)。router.py 已于 2026-08-07 删除, 现直接调用
> `DataSourceContext.get_data_source()` 或 `TushareDataSource()`。

### 规范路径: 程序化 (Python)

```python
from analysis_v2.core.data_context import DataSourceContext

src = DataSourceContext.get_data_source()
df = src.get_fund_share("510300.SH", "2024-01-01", "2024-12-31")
print(df.shape)  # (244, 4): ts_code / fd_share / fund_type / market
print(df.columns.tolist())  # ['ts_code', 'fd_share', 'fund_type', 'market']
```

> **注意**: `fund_share` 不在 `data sync daily` / `event` 计划里 (tushare
> 季频披露, 不是日频表); 程序化按需拉取是规范用法。

---

## 验证命令

```bash
# 1. 框架方法均已暴露
python3 -c "
from analysis_v2.core.data_context import DataSourceContext
from analysis_v2.data.event_live import fetch
src = DataSourceContext.get_data_source()
print('get_dragon_tiger_list:', hasattr(src, 'get_dragon_tiger_list'))
print('get_fund_nav:', hasattr(src, 'get_fund_nav'))
print('get_fund_share:', hasattr(src, 'get_fund_share'))
print('fetch(\"dragon_tiger\"):', 'dragon_tiger' in __import__('analysis_v2.data.event_live', fromlist=['supported_tables']).supported_tables())
"

# 2. 拉测试 (返回真实数据, 不需要 token)
python3 -c "
from analysis_v2.core.data_context import DataSourceContext
src = DataSourceContext.get_data_source()
print(src.get_fund_share('510300.SH', '2024-01-01', '2024-12-31').shape)
print(src.get_fund_nav('510300.SH', '2024-01-01', '2024-12-31').shape)
"

# 3. 回归测试 (32 个)
uv run python3 -m pytest tests/test_etf_timing_factors.py tests/test_etf_timing_v2_upgrades.py -v --no-cov
```
