"""StockDB Python SDK（sync + async + batch/pipeline）。

兼容闭源版 import 风格：
    from stockdb import init, rd
    rd.get("日k:600633:20260625")
    rd.vals("日k", "600633", "20260620<20260626")

高级 SDK：
    from stockdb import StockDBClient
    client = StockDBClient()
    client.get_data("600633", start="20260620", end="20260626", frequency="1d")
"""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from stockdb._core import DEFAULT_HOST, DEFAULT_PORT, is_valid_code, normalize_code
from stockdb.fq import apply_fq
from stockdb.resample import resample


class _Pipeline:
    """批量操作管道（兼容 rd.pipe().mget/mvals）。"""

    def __init__(self, client: StockDBClient):
        self.client = client
        self.ops: list[tuple[str, str, str, str]] = []

    def mget(self, table: str, k1: str, k2: str = "*") -> _Pipeline:
        self.ops.append(("get", table, k1, k2))
        return self

    def mvals(self, table: str, k1: str, k2: str = "*") -> _Pipeline:
        self.ops.append(("vals", table, k1, k2))
        return self

    def __call__(self) -> list[Any]:
        return [self.client._query(op[0], op[1], op[2], op[3]) for op in self.ops]

    async def __acall__(self) -> list[Any]:
        return [
            await self.client._aquery(op[0], op[1], op[2], op[3]) for op in self.ops
        ]

    def __iter__(self):
        return iter(self())

    def __await__(self):
        return self.__acall__().__await__()


class StockDBClient:
    """StockDB HTTP 客户端。"""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        base_url: str | None = None,
    ):
        self.base_url = base_url or f"http://{host}:{port}"
        self._client = httpx.Client(base_url=self.base_url, timeout=30.0)
        self._async_client: httpx.AsyncClient | None = None

    def _query(self, cmd: str, table: str, k1: str, k2: str = "*") -> Any:
        r = self._client.get(
            "/", params={"cmd": cmd, "t": table, "k1": k1, "k2": k2}
        )
        r.raise_for_status()
        return r.json()

    async def _aquery(self, cmd: str, table: str, k1: str, k2: str = "*") -> Any:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                base_url=self.base_url, timeout=30.0
            )
        r = await self._async_client.get(
            "/", params={"cmd": cmd, "t": table, "k1": k1, "k2": k2}
        )
        r.raise_for_status()
        return r.json()

    def pipe(self) -> _Pipeline:
        return _Pipeline(self)

    def get(self, table: str, k1: str, k2: str | None = None) -> Any:
        return self._query("get", table, k1, k2 or "*")

    def vals(self, table: str, k1: str, k2: str = "*") -> list[Any]:
        return self._query("vals", table, k1, k2)

    def keys(self, table: str, k1: str = "all:", k2: str = "*") -> list[str]:
        return self._query("keys", table, k1, k2)

    def _build_time_query(
        self,
        start: str | None,
        end: str | None,
        desc: bool,
    ) -> str:
        if not start and not end:
            return "*"
        if desc:
            s_val = start if start else "N"
            e_val = end if end else "N"
            return f"{e_val}>{s_val}"
        s_val = start if start else "N"
        e_val = end if end else "N"
        return f"{s_val}<{e_val}"

    def get_data(
        self,
        code: str | list[str],
        start: str | None = None,
        end: str | None = None,
        frequency: str = "1d",
        fields: str | list[str] | None = None,
        limit: int | None = None,
        desc: bool = False,
        as_df: bool = False,
        fq: str | None = "qfq",
    ) -> list[dict[str, Any]] | dict[str, list[dict[str, Any]]] | Any:
        """获取 K 线数据（同步）。"""
        codes: list[str]
        if isinstance(code, list):
            codes = code
            is_batch = True
        else:
            codes = [code]
            is_batch = False

        table = "分钟k" if frequency in ("1m", "5m", "15m", "30m", "60m") else "日k"

        # 分钟级日期补全
        if frequency in ("1m", "5m", "15m", "30m", "60m"):
            if start and len(start) == 8:
                start = start + "000000"
            if end and len(end) == 8:
                end = end + "235959"

        time_query = self._build_time_query(start, end, desc)

        data_dict: dict[str, list[dict[str, Any]]] = {}
        for c in codes:
            c = normalize_code(c)
            if not is_valid_code(c):
                raise ValueError(f"invalid code: {c}")
            records = self._query("vals", table, f"key:{c}", time_query)
            records = [r for r in records if r is not None]
            if fq in ("qfq", "hfq"):
                factors = self._load_fq_factors(c)
                records = apply_fq(records, factors, fq, c)
            if frequency not in ("1d", "1m"):
                records = resample(records, frequency)
            records = sorted(records, key=lambda x: x.get("date", 0), reverse=desc)
            if limit is not None:
                records = records[:limit]
            if fields:
                records = self._filter_fields(records, fields)
            data_dict[c] = records

        if is_batch:
            if as_df:
                return self._to_dataframe(data_dict, fields)
            return data_dict
        single = data_dict[codes[0]]
        if as_df:
            return self._to_dataframe({codes[0]: single}, fields)
        return single

    async def get_data_async(
        self,
        code: str | list[str],
        start: str | None = None,
        end: str | None = None,
        frequency: str = "1d",
        fields: str | list[str] | None = None,
        limit: int | None = None,
        desc: bool = False,
        as_df: bool = False,
        fq: str | None = "qfq",
    ) -> list[dict[str, Any]] | dict[str, list[dict[str, Any]]] | Any:
        """获取 K 线数据（异步）。"""
        codes: list[str]
        if isinstance(code, list):
            codes = code
            is_batch = True
        else:
            codes = [code]
            is_batch = False
        table = "分钟k" if frequency in ("1m", "5m", "15m", "30m", "60m") else "日k"

        if frequency in ("1m", "5m", "15m", "30m", "60m"):
            if start and len(start) == 8:
                start = start + "000000"
            if end and len(end) == 8:
                end = end + "235959"

        time_query = self._build_time_query(start, end, desc)

        data_dict: dict[str, list[dict[str, Any]]] = {}
        for c in codes:
            c = normalize_code(c)
            records = await self._aquery("vals", table, f"key:{c}", time_query)
            records = [r for r in records if r is not None]
            if fq in ("qfq", "hfq"):
                factors = await self._a_load_fq_factors(c)
                records = apply_fq(records, factors, fq, c)
            if frequency not in ("1d", "1m"):
                records = resample(records, frequency)
            records = sorted(records, key=lambda x: x.get("date", 0), reverse=desc)
            if limit is not None:
                records = records[:limit]
            if fields:
                records = self._filter_fields(records, fields)
            data_dict[c] = records

        if is_batch:
            if as_df:
                return self._to_dataframe(data_dict, fields)
            return data_dict
        single = data_dict[codes[0]]
        if as_df:
            return self._to_dataframe({codes[0]: single}, fields)
        return single

    def _load_fq_factors(self, code: str) -> dict[str, float]:
        factors = self._query("vals", "复权", f"key:{code}", "*")
        return {
            str(f.get("date")): float(f.get("cum", 1.0))
            for f in factors
            if isinstance(f, dict) and "cum" in f
        }

    async def _a_load_fq_factors(self, code: str) -> dict[str, float]:
        factors = await self._aquery("vals", "复权", f"key:{code}", "*")
        return {
            str(f.get("date")): float(f.get("cum", 1.0))
            for f in factors
            if isinstance(f, dict) and "cum" in f
        }

    @staticmethod
    def _filter_fields(
        records: list[dict[str, Any]], fields: str | list[str]
    ) -> list[list[Any]]:
        if isinstance(fields, str):
            fields = [f.strip() for f in fields.split(",")]
        return [[item.get(f) for f in fields] for item in records]

    @staticmethod
    def _to_dataframe(
        data_dict: dict[str, list[dict[str, Any]]], fields: Any
    ) -> Any:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("as_df=True requires pandas") from exc
        rows: list[dict[str, Any]] = []
        for c, records in data_dict.items():
            for r in records:
                if fields and isinstance(fields, str):
                    fields_list = [f.strip() for f in fields.split(",")]
                    d = {"code": c, **dict(zip(fields_list, r))}
                else:
                    d = r.copy()
                    d["code"] = c
                rows.append(d)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        cols = ["code"] + [col for col in df.columns if col != "code"]
        return df[cols]

    def close(self) -> None:
        self._client.close()
        if self._async_client:
            asyncio.run(self._async_client.aclose())
