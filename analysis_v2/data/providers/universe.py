"""AShareUniverse — `UniverseProvider` 协议的 as-of 实现（T5）。

复用现有表（`index_weight` / `stock_info` / `daily_basic`），不重新实现
数据获取；只在其上包一层"给定日期返回当日快照"的查询语义。

三条不可违反的规则（任务文档
`docs/plans/backend_tasks/T5_pit_providers.md` §3.2）：
  1. as-of：精确按 date 匹配已落盘快照，绝不用"最新可得值"顶替。
  2. 缺失即失败：日期/指数/排除项没有真实数据源 → 抛 `ProviderDataMissing`，
     绝不返回空集或部分结果冒充完整答案。
  3. 只读：本模块只调用 `store.read`，不写入、不使目录失效。

支持的 `universe_name`（任务文档 §3.3）：
  all                           全部已上市未退市 A 股（`stock_info` 静态事实）
  top{N}                        按当日 `daily_basic.total_mv` 排序取前 N（如 top300）
  csi300/csi500/csi1000/csi2000/csiA500/csi_all
                                 中证指数成分（`index_weight` 表，weight>0）
  wind_smallcap                 万得小市值指数——**无数据源**，抛 `ProviderDataMissing`
  star_chinext                  科创板(688/689) + 创业板(300/301) symbol 前缀，
                                 派生自 symbol 编码规则，不依赖额外数据表

统一排除项（`UniverseExclusions`，任务文档 §3.3 "统一叠加的可配置排除项"）：
  exclude_st / exclude_suspended  **没有历史 PIT 数据源**：`stock_info.
                                   special_name` 只是抓取那一刻
                                   （fetch_date）的当前状态，没有逐日历史
                                   版本——拿它去回答"某支股票在历史某天是否
                                   ST/停牌"本身就是一次伪造的 as-of 查询，
                                   会静默引入前视偏差。请求为 True 时直接
                                   抛 `ProviderDataMissing`，不会假装排除了
                                   任何股票。
  min_days_listed                  用 `stock_info.list_date`（上市日是不随
                                   查询日期变化的静态事实，用它计算某历史
                                   日期是否已上市满 N 日不构成前视偏差）
  exclude_delisted                  用 `stock_info.delist_date`（同上，静态
                                   事实）；默认 False——`universe_name="all"`
                                   已经无条件排除退市股（见
                                   `_listed_as_of`），这个开关是给
                                   index/top{N} 这类 universe 用的*额外*
                                   排除项
  cap_min / cap_max                  用 `daily_basic.total_mv` 当日快照
                                   （daily 频度表，真实 as-of）
  blacklist                          纯集合运算，不依赖数据源
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from analysis_v2.core.exceptions import ProviderDataMissing

from ._store import ReadableStore, default_store, to_date_str

# 中证指数代码别名 → 真实 index_code（也被 benchmark.py 复用，因此公开）。
INDEX_CODE_ALIASES: dict[str, str] = {
    "csi300": "000300.SH",
    "csi500": "000905.SH",
    "csi1000": "000852.SH",
    "csi2000": "932000.SH",
    "csiA500": "000510.SH",
    "csi_all": "000985.SH",
}

_STAR_CHINEXT_PREFIXES = ("688", "689", "300", "301")


@dataclass(frozen=True)
class UniverseExclusions:
    """universe 成员排除项配置，见模块 docstring。"""

    exclude_st: bool = False
    exclude_suspended: bool = False
    min_days_listed: int = 0
    # 默认 False：universe_name="all" 本身已经在 `_listed_as_of` 里无条件
    # 用 list_date/delist_date 排除退市股（不经过这个开关），这里的开关是
    # 给 index/top{N} 这类不经过 `_listed_as_of` 的 universe 提供的*额外*
    # 排除项——默认关闭，避免"查一下 csi300 当天成分"这种最基础的查询也
    # 被迫要求调用方额外准备 stock_info 快照。
    exclude_delisted: bool = False
    cap_min: float | None = None
    cap_max: float | None = None
    blacklist: frozenset[str] = field(default_factory=frozenset)


class AShareUniverse:
    """As-of A 股股票池成员查询（`UniverseProvider` 实现）。"""

    def __init__(
        self,
        store: ReadableStore | None = None,
        exclusions: UniverseExclusions | None = None,
    ) -> None:
        self._store = store or default_store()
        self._exclusions = exclusions or UniverseExclusions()

    def members(self, date: pd.Timestamp, universe_name: str) -> set[str]:
        d = pd.Timestamp(date)
        base = self._resolve_base(d, universe_name)
        return self._apply_exclusions(d, base)

    # ── base universe resolution ────────────────────────────────────────
    def _resolve_base(self, d: pd.Timestamp, universe_name: str) -> set[str]:
        if universe_name == "all":
            return self._listed_as_of(d)
        if universe_name == "wind_smallcap":
            msg = (
                "universe_name='wind_smallcap' 无数据源：万得小市值指数"
                "成分未接入本仓库任何数据表"
            )
            raise ProviderDataMissing(msg)
        if universe_name == "star_chinext":
            listed = self._listed_as_of(d)
            return {
                s for s in listed if _bare_code(s).startswith(_STAR_CHINEXT_PREFIXES)
            }
        if universe_name in INDEX_CODE_ALIASES:
            return self._index_members(d, INDEX_CODE_ALIASES[universe_name])
        if universe_name.startswith("top"):
            return self._top_n_by_market_cap(d, _parse_top_n(universe_name))
        raise ValueError(f"未知 universe_name: {universe_name!r}")

    def _listed_as_of(self, d: pd.Timestamp) -> set[str]:
        info = self._stock_info_snapshot()
        if info.empty:
            msg = "stock_info 无数据，无法判定 all 股票池"
            raise ProviderDataMissing(msg)
        listed = info["list_date"].notna() & (info["list_date"] <= d)
        not_yet_delisted = info["delist_date"].isna() | (info["delist_date"] > d)
        return set(info.loc[listed & not_yet_delisted, "symbol"])

    def _stock_info_snapshot(self) -> pd.DataFrame:
        # stock_info 是 meta/fetch_date 分区表，list_date/delist_date 是
        # 静态事实（不随抓取时刻变化）——取全表按 symbol 去重保留最新一条
        # fetch_date 即可。这不是"用最新值顶替历史 as-of 查询"：这里查询
        # 的对象本身（上市/退市日）不会因为查询日期不同而改变。
        df = self._store.read("stock_info")
        if df.empty:
            return df
        return df.sort_values("fetch_date").drop_duplicates("symbol", keep="last")

    def _index_members(self, d: pd.Timestamp, index_code: str) -> set[str]:
        df = self._store.read(
            "index_weight", where={"index_code": index_code, "date": to_date_str(d)}
        )
        if df.empty:
            raise ProviderDataMissing(
                f"index_weight 在 index_code={index_code} date={d.date()} "
                "无快照——超出数据覆盖范围或非交易日"
            )
        return set(df.loc[df["weight"].fillna(0) > 0, "symbol"])

    def _top_n_by_market_cap(self, d: pd.Timestamp, n: int) -> set[str]:
        cap = self._store.read("daily_basic", where={"date": to_date_str(d)})
        if cap.empty:
            raise ProviderDataMissing(
                f"daily_basic 在 date={d.date()} 无快照，无法计算 top{n}"
            )
        ranked = cap.dropna(subset=["total_mv"]).sort_values(
            "total_mv", ascending=False
        )
        return set(ranked["symbol"].head(n))

    # ── exclusions ───────────────────────────────────────────────────────
    def _apply_exclusions(self, d: pd.Timestamp, base: set[str]) -> set[str]:
        ex = self._exclusions
        result = set(base)

        if ex.exclude_st or ex.exclude_suspended:
            requested = [
                name
                for name, on in (
                    ("exclude_st", ex.exclude_st),
                    ("exclude_suspended", ex.exclude_suspended),
                )
                if on
            ]
            raise ProviderDataMissing(
                f"排除项 {requested} 无历史 PIT 数据源（ST/停牌没有逐日历史"
                "版本，只有取数时刻的当前快照），拒绝静默放行——请关闭该"
                "排除项，或接入真实历史数据源后再用"
            )

        if ex.min_days_listed > 0 or ex.exclude_delisted:
            info = self._stock_info_snapshot()
            if info.empty:
                msg = "stock_info 无数据，无法计算上市天数/退市排除"
                raise ProviderDataMissing(msg)
            idx = info.set_index("symbol")
            if ex.min_days_listed > 0:
                for s in list(result):
                    ld = idx["list_date"].get(s)
                    if pd.isna(ld) or (d - ld).days < ex.min_days_listed:
                        result.discard(s)
            if ex.exclude_delisted:
                for s in list(result):
                    dd = idx["delist_date"].get(s)
                    if pd.notna(dd) and dd <= d:
                        result.discard(s)

        if ex.cap_min is not None or ex.cap_max is not None:
            cap = self._store.read("daily_basic", where={"date": to_date_str(d)})
            if cap.empty:
                raise ProviderDataMissing(
                    f"daily_basic 在 date={d.date()} 无快照，无法应用市值上下限排除"
                )
            cap_map = cap.set_index("symbol")["total_mv"]
            for s in list(result):
                mv = cap_map.get(s)
                if mv is None or pd.isna(mv):
                    result.discard(s)
                    continue
                if ex.cap_min is not None and mv < ex.cap_min:
                    result.discard(s)
                elif ex.cap_max is not None and mv > ex.cap_max:
                    result.discard(s)

        if ex.blacklist:
            result -= set(ex.blacklist)

        return result


def _parse_top_n(universe_name: str) -> int:
    suffix = universe_name[len("top") :]
    if not suffix.isdigit():
        raise ValueError(
            f"未知 universe_name: {universe_name!r}（top{{N}} 的 N 必须是数字）"
        )
    return int(suffix)


def _bare_code(symbol: str) -> str:
    return symbol.split(".", maxsplit=1)[0]


__all__ = ["INDEX_CODE_ALIASES", "AShareUniverse", "UniverseExclusions"]
