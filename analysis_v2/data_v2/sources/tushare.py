"""TushareSource：实现 data_download_v2.DownloadSource 协议。

只做远程调用：调 SDK、字段重命名、单位换算。不读写 data_cache/，不做跨源
fallback，不做增量判断，不做派生列计算（那是 writer.py 的 transform 或
compute_missing_derived_fields 的职责）。

见 docs/design/data_v2_and_data_download_v2_20260803.md §4、§7.1。

首批只实现 market 域两张试点表的取数：
- stock_daily：raw OHLCV（未复权），走 pro.daily()。amplitude/turnover_rate
  这两列 pro.daily() 不返回，本轮不合并 daily_basic() 端点，留空（NA）——
  已知缺口，不是遗漏，见 docs/plans/data_v2_migration_plan_20260803.md P2
  执行记录。
- adj_factor：复权因子，走 pro.adj_factor()。
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from ...core.date_utils import tushare_date

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_STOCK_DAILY_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "pre_close",
    "change", "change_pct", "volume", "amount", "adjust", "_source",
]
_ADJ_FACTOR_COLUMNS = ["symbol", "date", "adj_factor", "_source"]


class TushareSource:
    """`data_download_v2.DownloadSource` 协议的 Tushare 实现。"""

    name = "tushare"

    def __init__(self, token: str | None = None) -> None:
        self._token = token or os.environ.get("ANALYSIS_TUSHARE_TOKEN", "")
        self._pro: Any | None = None

    def _ensure_pro(self) -> Any:
        if self._pro is not None:
            return self._pro
        if not self._token:
            raise RuntimeError("ANALYSIS_TUSHARE_TOKEN 未设置，TushareSource 无法初始化")
        import tushare as ts  # noqa: PLC0415

        ts.set_token(self._token)
        raw_pro = ts.pro_api(timeout=30)
        # SDK 硬编码走 http://api.waditu.com/dataapi；部分网络出口只放行 https，
        # 会被 403 静默吞成空 DataFrame。强制 https 是 http 的严格超集。
        raw_pro._DataApi__http_url = "https://api.waditu.com/dataapi"
        self._pro = raw_pro
        return self._pro

    def fetch(
        self,
        table: str,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        pro = self._ensure_pro()
        if table == "stock_daily":
            return self._fetch_stock_daily(pro, start, end, symbols)
        if table == "adj_factor":
            return self._fetch_adj_factor(pro, start, end, symbols)
        raise ValueError(f"TushareSource 不支持表 {table!r}")

    def _call_kwargs(
        self,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> dict[str, str]:
        ts_start = tushare_date(start) if start else None
        ts_end = tushare_date(end) if end else None
        kwargs: dict[str, str] = {}
        if symbols:
            kwargs["ts_code"] = ",".join(symbols)
        if ts_start and ts_start == ts_end:
            kwargs["trade_date"] = ts_start
        else:
            if ts_start:
                kwargs["start_date"] = ts_start
            if ts_end:
                kwargs["end_date"] = ts_end
        return kwargs

    def _fetch_stock_daily(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        raw = pro.daily(**self._call_kwargs(start, end, symbols))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=_STOCK_DAILY_COLUMNS)
        df = raw.rename(
            columns={
                "ts_code": "symbol",
                "trade_date": "date",
                "vol": "volume",
                "pct_chg": "change_pct",
            }
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        # Tushare daily() 的 vol 单位是手（100 股），amount 单位是千元；
        # 统一转换为股、元（与旧 tushare_adapter.py 的换算一致，双跑对拍验证过）。
        df["volume"] = df["volume"] * 100
        df["amount"] = df["amount"] * 1000
        df["adjust"] = "none"
        df["_source"] = "tushare"
        return df[_STOCK_DAILY_COLUMNS]

    def _fetch_adj_factor(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        raw = pro.adj_factor(**self._call_kwargs(start, end, symbols))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=_ADJ_FACTOR_COLUMNS)
        df = raw.rename(columns={"ts_code": "symbol", "trade_date": "date"})
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        df["_source"] = "tushare"
        return df[_ADJ_FACTOR_COLUMNS]
