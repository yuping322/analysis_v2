# B11 — etf_timing 因子族:从裸函数迁移到 FactorBase 注册

> **来源**: `analysis_v2/factors/etf_timing/` 31 个 `compute_*` 裸函数
> **目标**: 全部改写为 `FactorBase` / `MacroFactorBase` 子类并 `@FactorRegistry.register`
> **依赖**: 系统已有 `MacroFactorBase`、`market_breadth.py`、`northbound.py`、`cross_asset_momentum.py`、`defense_event.py`、`signals/rsrs.py`
> **状态**: 草案 v1 — 2026-07-23
> **临时栖息地**: `scripts/wip_etf_timing/`(先移出 `factors/`,完工后再迁回)

---

## 目录

1. [背景与问题](#1-背景与问题)
2. [范围与覆盖矩阵](#2-范围与覆盖矩阵)
3. [目标架构](#3-目标架构)
4. [迁移分项](#4-迁移分项)
5. [数据加载策略](#5-数据加载策略)
6. [策略侧改动](#6-策略侧改动)
7. [测试与验证](#7-测试与验证)
8. [执行步骤](#8-执行步骤)
9. [风险与缓解](#9-风险与缓解)
10. [完工标准](#10-完工标准)

---

## 1. 背景与问题

`analysis_v2/factors/etf_timing/` 是 2026-07-22 落地的 ETF 择时因子族,按 D1–D10 十维度设计:

```
etf_timing/
├── trend/            D1 趋势   (5 个文件)
├── volatility/       D2 波动   (3 个)
├── breadth/          D3 广度   (4 个)
├── money_flow/       D4 资金   (3 个)
├── industry_rotation/ D5 轮动 (4 个)
├── sentiment/        D6 情绪   (2 个)
├── valuation/        D7 估值   (3 个)
├── macro/            D8 宏观   (4 个)
├── event/            D9 事件   (空目录)
└── etf_specific/     D10 ETF特有 (2 个)
```

共 31 个文件,全为裸函数 `compute_*(...)`,**未注册到 `FactorRegistry`**,导致:

1. CLI `factor list` / `factor pool` / `factor fetch` 看不到 — `factor list --category etf_timing` 返回空
2. 不能用 `FactorEval` 做 IC / 分组收益评估
3. 不能进入 `factor_batch` 管道批量计算
4. 不能进入 `mining` 挖掘流程
5. 数据加载直接 `pd.read_parquet(base / f"date={d}" / "data.parquet")` 违反 AGENTS.md §"事件驱动数据按需实时拉" — `dragon_tiger` / `limit_up_pool` / `limit_down_pool` 已在 11 张 event 表清单内
6. 与系统已有因子重复严重(`market_breadth`、`northbound`、`cross_asset_momentum`、`defense_event`、`signals/rsrs` 等已实现等价语义)
7. 唯一消费方 `strategies/etf_timing_gated.py` 通过函数级 lazy import 引用 6 个 compute_*,且该策略本身的注册也没被自动加载机制触发(`strategies/registry.py:692-700` 清单中无此项)

**判定**:**位置符合 ADR-0004 + AGENTS.md**(因子唯一实现位置在 `factors/`),**实现风格违规**。应整体改写为 `FactorBase` / `MacroFactorBase` 子类注册,而非保留为裸函数。

---

## 2. 范围与覆盖矩阵

按 31 个 `compute_*` 与系统已有因子的覆盖关系,分四类:

### 2.1 A 类:完全重复 — 删除(8 个)

| etf_timing 文件 | 已有等价因子 | 等价理由 |
|---|---|---|
| `breadth/ad_line.py` | `factors/market_breadth.py::adv_decl_line`(别名 `AD_LINE`) | 同语义(净上涨家数累积) |
| `breadth/advance_ratio.py` | `factors/market_breadth.py::adv_decl_ratio` | 同语义(上涨/下跌家数比) |
| `breadth/new_high_low_diff.py` | `factors/portfolio_theme.py::_industry_nh_nl` | 已有 NH-NL 面板逻辑 |
| `macro/usd_index_trend.py` | `factors/cross_asset_momentum.py::fx_ts_momentum` | USD/CNY 252d 时序动量已注册 |
| `macro/yield_term_spread.py` | `factors/macro.py` 利率引擎 + `defense_macro::macro_spread_beta_*` | 10Y-2Y 已被 spread beta 覆盖 |
| `macro/m2_social_financing.py` | `factors/macro.py::liquidity_regime` | m2+信用框架已合成 |
| `macro/pmi_signal.py` | `factors/macro.py::_PURE_MACRO_DEFS` | 生成式注册,缺 pmi 一项,补一行即可 |
| `volatility/rsrs_zscore.py` | `signals/rsrs.py::compute_rsrs_slopes` | 已被 `etf_rotation_rsrs_strategy` 消费 |

### 2.2 B 类:被策略消费 — 必迁(6 个)

`strategies/etf_timing_gated.py:74-83` 引用:

| 文件 | 注册名 |
|---|---|
| `trend/donchian_breakout.py` | `etf_donchian_breakout` |
| `trend/adx.py` | `etf_adx_trend` |
| `money_flow/north_money.py` | `etf_north_money_signal_z`(10d 累计 z-score) |
| `industry_rotation/large_small_rotation.py` | `etf_large_small_rotation` |
| `valuation/index_pe_percentile.py` | `etf_index_pe_percentile` |
| `macro/usd_index_trend.py` | **不迁** — 改用 `cross_asset_momentum::fx_ts_momentum` |

> 注:`macro/yield_term_spread.py` / `macro/m2_social_financing.py` / `macro/pmi_signal.py` 三个 macro 中,只有 usd 在策略 gate 名单(D8_usd),但它已在 A 类删除清单 — 策略 D8_usd gate 改成调 `fx_ts_momentum` 因子。

### 2.3 C 类:孤立的"裸函数已有同语义兄弟" — 改写为注册因子(14 个)

| 文件 | 注册名 | 基类 |
|---|---|---|
| `trend/ma_alignment.py` | `etf_ma_alignment` | `ETFTimingSymbolFactor` |
| `trend/macd_cross.py` | `etf_macd_cross_signal` | `ETFTimingSymbolFactor` |
| `trend/trend_r2.py` | `etf_trend_r2_60d` | `ETFTimingSymbolFactor` |
| `volatility/realized_vol.py` | `etf_realized_vol_pct_60d` | `ETFTimingMarketFactor` |
| `volatility/vol_target.py` | `etf_vol_target_weight` | `ETFTimingMarketFactor` |
| `money_flow/margin_change.py` | `etf_margin_balance_chg_5d` | `ETFTimingMarketFactor` |
| `money_flow/super_large_inflow.py` | `etf_super_large_inflow_z` | `ETFTimingMarketFactor` |
| `valuation/dividend_yield_premium.py` | `etf_div_yield_premium` | `ETFTimingMarketFactor` |
| `valuation/eyby.py` | `etf_eyby` | `ETFTimingMarketFactor` |
| `industry_rotation/industry_momentum.py` | `etf_ind_mom_12m1m` | `ETFTimingMarketFactor` |
| `industry_rotation/industry_mansfield.py` | `etf_ind_mansfield_rs_240d` | `ETFTimingMarketFactor` |
| `industry_rotation/industry_crowding.py` | `etf_ind_crowding_5_60` | `ETFTimingMarketFactor` |
| `industry_rotation/industry_breadth.py` | `etf_industry_breadth_chg_pct` | `ETFTimingMarketFactor` |

> `trend/adx.py` 与 `trend/donchian_breakout.py` 在 B 类(被策略消费),合并计入 B 类。

### 2.4 D 类:聚合视图 / 事件驱动 — 改写并走 EventLive(4 个)

| 文件 | 注册名 | 数据来源 |
|---|---|---|
| `sentiment/dragon_tiger_activity.py` | `etf_dt_activity_5_60` | `EventLive().dragon_tiger(date)` |
| `sentiment/limit_up_ratio.py` | `etf_limit_up_ratio_5d_ma` | `EventLive().fetch("limit_up_pool")` + `fetch("limit_down_pool")` |
| `etf_specific/ah_premium.py` | `etf_ah_premium_z_60d` | `data_source.get_ah_premium()`(或在 `AutoDataSource` 加方法) |
| `etf_specific/etf_dispersion.py` | `etf_dispersion_20d` | `data_source.get_etf_hist()` |

### 2.5 E 类:空目录 — 删除

`event/__init__.py` 为空,`D9 事件` 维度全部已被 `factors/defense_event.py` 覆盖(`dt_*` 个股级 5 个 + `limit_up_flag` / `limit_down_flag` / `limit_*_times` / `limit_*_20d_count`)。直接删 `etf_timing/event/` 整个目录。

### 总数

- 删除:8 + 1(空目录) = 9 个文件/目录
- 改写注册:6(B 类) + 14(C 类) + 4(D 类) = 24 个因子
- 净产物:24 个注册因子(其中 1 个 north_money 由"删除列表回收到 B 类"产生)

---

## 3. 目标架构

### 3.1 新增 `_base.py`

```python
# analysis_v2/factors/etf_timing/_base.py
"""ETF 择时因子基类:
- ETFTimingSymbolFactor: 个股级,需要 high/low/close,继承 FactorBase
- ETFTimingMarketFactor:  市场级,广播到全部 symbol,继承 MacroFactorBase
"""
from __future__ import annotations
from analysis_v2.factors.base import FactorBase
from analysis_v2.factors.macro_base import MacroFactorBase


class ETFTimingSymbolFactor(FactorBase):
    category = "etf_timing"


class ETFTimingMarketFactor(MacroFactorBase):
    category = "etf_timing"
    _broadcast_to_all = True
```

### 3.2 单文件骨架示例

```python
# analysis_v2/factors/etf_timing/trend/donchian_breakout.py
"""D1 R-Q1.3: Donchian 20 日通道突破(ETF 择时因子)。"""
from __future__ import annotations
import pandas as pd

from analysis_v2.core.utils import trim_result
from .._base import ETFTimingSymbolFactor
from ...base import FactorRegistry


@FactorRegistry.register("etf_donchian_breakout", aliases=["ETF_DONCHIAN_BREAKOUT"])
class ETFDonchianBreakoutFactor(ETFTimingSymbolFactor):
    name = "etf_donchian_breakout"
    description = "Donchian 20d 突破: close > 前 20d max(high) → 1, 否则 0"
    min_history = 25
    detail = (
        "数据来源:get_stock_daily(qfq)\n"
        "构造/计算方法:prev_high = high.shift(1).rolling(20).max(); signal = close > prev_high\n"
        "符号处理/解读:1 = 突破,0 = 未突破\n"
        "缺失处理:前 20 日返回 0\n"
        "使用场景/局限:趋势启动信号,需配合 ADX 等强度指标过滤假突破"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch = max(count or 250, self.min_history + 30)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        prev_high = df["high"].shift(1).rolling(20, min_periods=20).max()
        sig = (df["close"] > prev_high).astype(float).fillna(0.0)
        return trim_result(sig, count)
```

### 3.3 包结构(目标)

```
analysis_v2/factors/etf_timing/
├── __init__.py           # docstring 列出 8 个维度
├── _base.py              # ETFTimingSymbolFactor / ETFTimingMarketFactor
├── trend/                # D1: donchian, adx, ma_alignment, macd_cross, trend_r2
├── volatility/           # D2: realized_vol, vol_target
├── breadth/              # D3: industry_breadth(ad_line/advance_ratio/new_high_low_diff 删除)
├── money_flow/           # D4: north_money_signal_z, margin_change, super_large_inflow
├── industry_rotation/    # D5: large_small_rotation, ind_mom, ind_mansfield, ind_crowding
├── sentiment/            # D6: dragon_tiger_activity, limit_up_ratio(EventLive)
├── valuation/            # D7: index_pe_percentile, eyby, dividend_yield_premium
├── macro/                # D8: 空(全删,usd/yield/m2/pmi 走系统已有)
└── etf_specific/         # D10: ah_premium, etf_dispersion
```

> D9 event 目录删除。

---

## 4. 迁移分项

按下表逐文件执行,每个文件改完跑一次 `analysis-v2 factor list --json | jq '.[] | select(.name=="etf_xxx")'`:

### 4.1 B 类 — 被策略消费(必迁,6 个)

| 文件 | 注册名 | 基类 | 数据来源 |
|---|---|---|---|
| `trend/donchian_breakout.py` | `etf_donchian_breakout` | Symbol | `get_stock_daily(qfq)` |
| `trend/adx.py` | `etf_adx_trend` | Symbol | `get_stock_daily` + `indicators.adx`(不再手算) |
| `money_flow/north_money.py` | `etf_north_money_signal_z` | Market | `data_source.get_north_money_holdings()` |
| `industry_rotation/large_small_rotation.py` | `etf_large_small_rotation` | Market | `data_source.get_index_daily()` HS300/CSI1000 |
| `valuation/index_pe_percentile.py` | `etf_index_pe_percentile` | Market | `data_source.get_index_valuation()` |
| ~~`macro/usd_index_trend.py`~~ | 删,改用 `cross_asset_momentum::fx_ts_momentum` | — | — |

### 4.2 C 类 — 孤立裸函数改写(13 个)

(见 §2.3 表)

### 4.3 D 类 — 事件驱动(4 个)

(见 §2.4 表)

### 4.4 A 类 — 删除(8 个 + event 空目录)

```
git rm analysis_v2/factors/etf_timing/breadth/ad_line.py
git rm analysis_v2/factors/etf_timing/breadth/advance_ratio.py
git rm analysis_v2/factors/etf_timing/breadth/new_high_low_diff.py
git rm analysis_v2/factors/etf_timing/macro/usd_index_trend.py
git rm analysis_v2/factors/etf_timing/macro/yield_term_spread.py
git rm analysis_v2/factors/etf_timing/macro/m2_social_financing.py
git rm analysis_v2/factors/etf_timing/macro/pmi_signal.py
git rm analysis_v2/factors/etf_timing/volatility/rsrs_zscore.py
git rm -r analysis_v2/factors/etf_timing/event/
```

> `breadth/__init__.py`、`volatility/__init__.py`、`macro/__init__.py` 中相应 import 同步删;`macro/` 目录全空后整体删除。

---

## 5. 数据加载策略

### 5.1 行情类(OLHCV / 指数 / ETF)

统一走 `data_source.get_stock_daily()` / `get_index_daily()` / `get_etf_hist()`,通过 `AutoDataSource` 自动路由本地缓存或实时拉取,**禁止裸 `pd.read_parquet`**。

### 5.2 宏观类(利率 / 汇率 / PMI / M2)

- 已经在 `MacroFactorBase._compute_macro()` 框架内的:用 `_make_reader("get_bond_yield", "yield_cn_10y")` 方式
- 新加的:在 `data_source` 上补 `get_pmi_index()` / `get_m2_supply()` 方法(若 abstract 上没声明,补 `NotImplementedError` 兜底)

### 5.3 事件类(dragon_tiger / limit_up_pool / limit_down_pool)

走 `analysis_v2.data.event_live.EventLive`(11 张 event 表已注册):

```python
from analysis_v2.data.event_live import EventLive

def _dragon_tiger_daily_count(start: str, end: str) -> pd.Series:
    live = EventLive()
    rows = {}
    for d in _trading_days(start, end):
        df = live.dragon_tiger(d.strftime("%Y-%m-%d"))
        rows[d] = len(df) if df is not None and not df.empty else 0
    return pd.Series(rows).sort_index()
```

**配额风险**:7 年回测区间要拉 ~1800 个日值,首次同步可能触发 Tushare 配额。
**缓解**:首次同步用 `fetch_event(table, write_cache=True)` 把全表落本地缓存一次,后续读本地。

---

## 6. 策略侧改动

### 6.1 修 `strategies/etf_timing_gated.py:74-83`

把 6 行函数体内 lazy import 改成 `FactorRegistry.get()`:

```python
# 改前
def _compute_gate_signal(gate_name, start, end, ...):
    from analysis_v2.factors.etf_timing.trend.donchian_breakout import compute_donchian_breakout
    from analysis_v2.factors.etf_timing.trend.adx import compute_adx
    from analysis_v2.factors.etf_timing.money_flow.north_money import compute_north_money_signal
    from analysis_v2.factors.etf_timing.industry_rotation.large_small_rotation import (
        compute_large_small_rotation,
    )
    from analysis_v2.factors.etf_timing.valuation.index_pe_percentile import (
        compute_index_pe_percentile,
    )
    from analysis_v2.factors.etf_timing.macro.usd_index_trend import compute_usd_index_trend

# 改后
def _compute_gate_signal(gate_name, start, end, ...):
    from analysis_v2.factors.base import FactorRegistry
    f_donchian = FactorRegistry.get("etf_donchian_breakout")
    f_adx      = FactorRegistry.get("etf_adx_trend")
    f_north    = FactorRegistry.get("etf_north_money_signal_z")
    f_ls       = FactorRegistry.get("etf_large_small_rotation")
    f_pe       = FactorRegistry.get("etf_index_pe_percentile")
    f_fx       = FactorRegistry.get("fx_ts_momentum")  # 来自 cross_asset_momentum
```

各 gate 分支调用相应 `.compute(symbol, end_date=...)` 或 `.compute_batch([symbols], ...)`。

### 6.2 D8_usd gate 行为变化

原 `compute_usd_index_trend` 是 60d 收益率 z-score 取反;`fx_ts_momentum` 是 252d 时序动量信号。**口径不同**。

**决策**:在 `etf_timing/macro/` 下保留一个新文件 `usd_index_trend.py`(回退 A 类删除决定),注册为 `etf_usd_index_trend_z`,实现 60d z-score 取反逻辑,但用 `data_source.get_currency_exchange_rate("usd_cny")` 而非裸 parquet。这样 D8_usd gate 行为不变。

→ A 类删除清单减 1 个(`macro/usd_index_trend.py`),变成 7 个;新写 1 个;净删除 7 个。

### 6.3 把 etf_timing_gated 加进 `strategies/registry.py:692-` 自动加载清单

```python
for _mod in (
    "analysis_v2.strategies.rfscore7_pb10_strategy",
    "analysis_v2.strategies.second_board_strategy",
    "analysis_v2.strategies.etf_rotation_rsrs_strategy",
    "analysis_v2.strategies.etf_kalman_rotation",
    "analysis_v2.strategies.etf_alpha_two_layer",
    "analysis_v2.strategies.etf_momentum_gated",
    "analysis_v2.strategies.etf_timing_gated",  # ← 新增
):
```

否则即使迁移完成,策略本身仍处于"未注册"状态,`analysis-v2 strategy list` 看不到。

---

## 7. 测试与验证

### 7.1 新增 `tests/factors/test_etf_timing_registry.py`(21 cases)

```python
class TestRegistration:
    @pytest.mark.parametrize("name,expected_alias,base", [
        ("etf_donchian_breakout", "ETF_DONCHIAN_BREAKOUT", "symbol"),
        ("etf_adx_trend",         "ETF_ADX_TREND",         "symbol"),
        ("etf_north_money_signal_z", "ETF_NORTH_MONEY_SIGNAL_Z", "market"),
        # ...24 个因子
    ])
    def test_factor_registered(self, name, expected_alias, base):
        from analysis_v2.factors.base import FactorRegistry
        f = FactorRegistry.get(name)
        assert f.name == name
        assert expected_alias in (f.aliases or [])
        assert f.category == "etf_timing"
        assert f.cross_sectional == (base == "market")


class TestNoBareComputeFunctions:
    """etf_timing 包内不应再有任何裸 `def compute_*` 顶层函数。"""
    def test_no_bare_compute(self):
        import subprocess
        out = subprocess.check_output(
            ["grep", "-rE", "^def compute_", "analysis_v2/factors/etf_timing/"]
        ).decode()
        assert out == "", f"Found bare compute_*:\n{out}"


class TestStrategyIntegration:
    @pytest.mark.parametrize("gate_name", [
        "D1_donchian", "D1_adx", "D4_north",
        "D5_large_small", "D7_pe", "D8_usd",
    ])
    def test_gate_signal_callable(self, gate_name):
        from analysis_v2.strategies.etf_timing_gated import _compute_gate_signal
        sig = _compute_gate_signal(gate_name, "2024-01-01", "2024-06-30")
        assert sig in (0.0, 1.0) or 0.0 <= sig <= 1.0
```

### 7.2 端到端验证命令(完工后跑)

```bash
# 1. 全部 24 个 etf_timing 因子注册可见
analysis-v2 factor list --category etf_timing --json | jq 'length'  # >= 24

# 2. 被策略消费的 6 个因子名字存在
analysis-v2 factor list --json | jq '.[].name' | grep -E 'etf_donchian_breakout|etf_adx_trend|etf_north_money_signal_z|etf_large_small_rotation|etf_index_pe_percentile|etf_usd_index_trend_z|fx_ts_momentum'

# 3. etf_timing_gated 注册到 ALL_STRATEGIES
analysis-v2 strategy list | grep etf_timing  # 7 行(6 单维度 + 1 composite)

# 4. 包内无裸 compute_*
grep -rE "^def compute_" analysis_v2/factors/etf_timing/  # 应空

# 5. 策略测试 + 因子契约测试全过
pytest tests/factors/test_etf_timing_registry.py -v --no-cov
pytest tests/strategies/test_etf_* -v --no-cov

# 6. lint + 类型检查
ruff format analysis_v2/factors/etf_timing/
ruff check analysis_v2/ --fix
mypy analysis_v2/factors/etf_timing/
```

---

## 8. 执行步骤

**临时栖息地原则**:先把整个 `analysis_v2/factors/etf_timing/` 移到 `scripts/wip_etf_timing/`,完工后再迁回。这样迁移过程中 `factors/` 目录保持干净,不会出现"半改完的半注册状态"被 CI / doctor 误判。

### 步骤 0 — 移出到 scripts(本次已完成)

```bash
mkdir -p scripts/wip_etf_timing
git mv analysis_v2/factors/etf_timing scripts/wip_etf_timing/
# 同步修 strategies/etf_timing_gated.py 的 6 个 import 路径
# (或先在 strategies 里加个临时 fallback,把这次 monkey-patch 留在策略层)
```

> 本次只做移出 + 写文档;策略路径修复与改写留到后续步骤。

### 步骤 1 — 在 `scripts/wip_etf_timing/` 下改写 `_base.py`

新增 `_base.py`,定义 `ETFTimingSymbolFactor` / `ETFTimingMarketFactor`。

### 步骤 2 — 删 A 类 7 个 + event 空目录

```bash
git rm scripts/wip_etf_timing/breadth/ad_line.py
git rm scripts/wip_etf_timing/breadth/advance_ratio.py
git rm scripts/wip_etf_timing/breadth/new_high_low_diff.py
git rm scripts/wip_etf_timing/macro/yield_term_spread.py
git rm scripts/wip_etf_timing/macro/m2_social_financing.py
git rm scripts/wip_etf_timing/macro/pmi_signal.py
git rm scripts/wip_etf_timing/volatility/rsrs_zscore.py
git rm -r scripts/wip_etf_timing/event/
# macro/ 全空,目录留空 __init__.py(后续步骤 6 D8_usd 回收再用)
```

### 步骤 3 — 改写 B 类 6 个文件

(§4.1 表,逐文件改写)

### 步骤 4 — 改写 C 类 13 个文件

(§4.2 表,逐文件改写)

### 步骤 5 — 改写 D 类 4 个文件(EventLive)

(§4.3 表,逐文件改写)

### 步骤 6 — 在 `scripts/wip_etf_timing/macro/usd_index_trend.py` 中重新落地 60d z-score 取反逻辑(用 `data_source.get_currency_exchange_rate`),保留 D8_usd gate 行为

### 步骤 7 — 修 `strategies/etf_timing_gated.py:74-83` 的 6 处 import 为 `FactorRegistry.get(...)`

### 步骤 8 — 在 `factors/__init__.py` 自动加载名单补:

```python
for sub in ("trend", "volatility", "breadth", "money_flow",
            "industry_rotation", "sentiment", "valuation",
            "macro", "etf_specific"):
    _import_factor_module(f"etf_timing.{sub}")
```

### 步骤 9 — 在 `strategies/registry.py:692-` 自动加载名单补 `"analysis_v2.strategies.etf_timing_gated"`

### 步骤 10 — 回迁

```bash
git mv scripts/wip_etf_timing analysis_v2/factors/etf_timing
```

### 步骤 11 — 写契约测试 + 端到端验证

(§7 全套)

### 步骤 12 — 文档同步

- `AGENTS.md` 目录树更新 `factors/etf_timing/` 子目录列表(D9 event 行删)
- `docs/factors/` 新增 `etf_timing_factors.md` 列 24 个因子总览
- 文档 §1 因子列表 / §3 目录树更新

---

## 9. 风险与缓解

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | `northbound.py::north_momentum` 是 20d 持仓变化率,而 etf_timing 原 `north_money` 是 10d 累计 z-score | D4_north gate IC 可能漂移 | 在 B 类保留 `etf_north_money_signal_z`,口径与原文件一致;**不挪用** northbound |
| R2 | `MacroFactorBase._broadcast_to_all=True` 与策略取单只 ETF 序列冲突 | 策略拿到的是广播到全市场的副本,语义不变但内存放大 | 6 个被策略消费的因子尽量用 `ETFTimingSymbolFactor`;策略内取数走 `.compute(symbol, ...)` 不走 `compute_batch` |
| R3 | `EventLive` 7 年回测 1800 个日值触发 Tushare 配额 | 首次回测卡死 | 首次同步走 `fetch_event(table, write_cache=True)` 落本地;后续读缓存 |
| R4 | `MacroFactorBase` 已包含 publish_lag、ffill、reindex trading_days | etf_timing 原本手写的 ffill / reindex 行为可能与基类不一致 | 改写时**只算核心信号**,外层 ffill/reindex 交给基类;对回归测试基线对齐 |
| R5 | `etf_timing_gated.py` 当前未被自动加载,迁移完成后注册可能仍跑不到 | `analysis-v2 strategy list` 看不到 etf_timing 策略 | 步骤 9 同步把它加进 `strategies/registry.py:692-` 自动加载清单 |
| R6 | `trend/adx.py` 原手算 ADX 与 `indicators.adx`(或 talib)结果有微小数值差 | 历史 IC 报告数字失真 | 在 `detail` 中注明口径切换;对 1-2 只 ETF 跑前后对比,差异 < 5% 接受 |
| R7 | 历史路径 `analysis_v2.factors.etf_timing.trend.donchian_breakout.compute_donchian_breakout` 在外部脚本可能被引用 | 删函数后老脚本崩 | `tests/factors/test_etf_timing_registry.py::TestNoBareComputeFunctions` 把关;同步 `grep -r "factors.etf_timing" scripts/ tests/` 一并修 |
| R8 | `_import_factor_module` 按需加载 + 装饰器副作用注册 — 必须触发一次 import | 因子虽定义但未 import,registry 为空 | 步骤 8 显式 `_import_factor_module("etf_timing.trend")` 等全部子包 |

---

## 10. 完工标准

全部满足才算完成:

- [ ] `analysis-v2 factor list --category etf_timing --json | jq 'length'` ≥ 24
- [ ] `grep -rE "^def compute_" analysis_v2/factors/etf_timing/` 空
- [ ] `grep -rE "pd.read_parquet" analysis_v2/factors/etf_timing/` 空
- [ ] `analysis-v2 strategy list | grep etf_timing` 输出 7 行(6 单维度 + 1 composite)
- [ ] `pytest tests/factors/test_etf_timing_registry.py -v --no-cov` 21/21 通过
- [ ] `pytest tests/strategies/test_etf_* -v --no-cov` 无新增失败
- [ ] `ruff check analysis_v2/factors/etf_timing/` 0 error
- [ ] `mypy analysis_v2/factors/etf_timing/` 0 error
- [ ] `scripts/wip_etf_timing/` 目录已删,代码全部回到 `analysis_v2/factors/etf_timing/`
- [ ] `AGENTS.md` 目录树与 `docs/factors/etf_timing_factors.md` 同步
- [ ] 在 `data_cache/temp/research/etf_timing_migration_<run_id>/` 留下迁移前后 IC 对比报告

---

## 附:覆盖关系详情

### 已有因子与本包重复对照

| etf_timing compute_* | 已有因子 | 文件位置 | 处理 |
|---|---|---|---|
| `compute_ad_line` | `adv_decl_line` | `factors/market_breadth.py:151` | 删 etf_timing |
| `compute_advance_ratio` | `adv_decl_ratio` | `factors/market_breadth.py:128` | 删 etf_timing |
| `compute_new_high_low_diff` | `_industry_nh_nl` | `factors/portfolio_theme.py:468` | 删 etf_timing |
| `compute_usd_index_trend`(本包内) | `fx_ts_momentum` | `factors/cross_asset_momentum.py:152` | 但口径不同,保留为 `etf_usd_index_trend_z` |
| `compute_yield_term_spread` | `macro_spread_beta_60` 等 | `factors/defense_macro.py:223-` | 删 etf_timing |
| `compute_m2_social_financing_gap` | `liquidity_regime` | `factors/macro.py:532` | 删 etf_timing |
| `compute_pmi_signal` | 补一行到 `_PURE_MACRO_DEFS` | `factors/macro.py` | 删 etf_timing,补 macro 表 |
| `compute_rsrs_zscore` | `compute_rsrs_slopes` | `signals/rsrs.py:16` | 删 etf_timing |

### 系统已有相近但口径不同的因子(保留 etf_timing 自己一份)

| etf_timing compute_* | 已有相近因子 | 差异 | 决策 |
|---|---|---|---|
| `compute_north_money_signal`(10d z) | `north_momentum`(20d 持仓变化率) | 窗口与标准化不同 | etf_timing 自己保留 |
| `compute_usd_index_trend`(60d z 取反) | `fx_ts_momentum`(252d 时序动量) | lookback 差 4 倍 | etf_timing 自己保留 |

---

> **附注**:本计划在执行过程中如发现新的覆盖关系或口径差异,应及时回填到本文档,作为后续 regression 基线。
