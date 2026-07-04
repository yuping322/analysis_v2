"""数据下载器 - 封装 AutoDataSource 执行下载计划"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd

from analysis_v2.core.config import (
    ALL_SYMBOLS_FILE,
    COMMODITY_FUTURES_AKS_CODES,
    INDICES,
    MARKET_DATA_DIR,
)
from analysis_v2.data_download.compute_index_valuation import (
    run as compute_index_valuation,
)
from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.data_download.plans import PLANS, get_plan

logger = logging.getLogger(__name__)


class DataDownloader:
    """数据下载器，封装 AutoDataSource 执行下载计划"""

    def __init__(self):
        self._fetcher = DataFetcher()
        self._symbols: list[str] | None = None
        self._user_symbols: set[str] | None = None
        self._user_start_date: str | None = None
        self._user_end_date: str | None = None

    def _get_fund_codes(self) -> list[str]:
        fund_list_dir = MARKET_DATA_DIR / "meta" / "fund_list"
        etf_list_dir = MARKET_DATA_DIR / "meta" / "etf_list"
        symbols: set[str] = set()
        for d, code_col in ((fund_list_dir, "fund_code"), (etf_list_dir, "etf_code")):
            if d.exists():
                parquet_files = list(d.rglob("*.parquet"))
                if parquet_files:
                    df = pd.concat(
                        [pd.read_parquet(p) for p in parquet_files],
                        ignore_index=True,
                    )
                    if code_col in df.columns:
                        symbols.update(df[code_col].dropna().unique())
                    elif "ts_code" in df.columns:
                        symbols.update(df["ts_code"].dropna().unique())
                    logger.info("Loaded %d codes from %s", len(symbols), d)
        if symbols:
            result = sorted(symbols)
            logger.info("Merged %d unique fund/ETF codes from fund_list + etf_list", len(result))
            return result
        logger.warning("No fund list found at %s or %s", fund_list_dir, etf_list_dir)
        return []

    def _get_etf_codes(self) -> list[str]:
        """Load ETF codes only (from etf_list table)."""
        etf_list_dir = MARKET_DATA_DIR / "meta" / "etf_list"
        if etf_list_dir.exists():
            parquet_files = list(etf_list_dir.rglob("*.parquet"))
            if parquet_files:
                df = pd.concat(
                    [pd.read_parquet(p) for p in parquet_files],
                    ignore_index=True,
                )
                for code_col in ("etf_code", "ts_code"):
                    if code_col in df.columns:
                        symbols = sorted(df[code_col].dropna().unique().tolist())
                        logger.info("Loaded %d ETF codes from %s", len(symbols), etf_list_dir)
                        return symbols
        logger.warning("No ETF list found at %s", etf_list_dir)
        return []

    def _get_symbols(self, symbol_filter: str | list[str] | None) -> list[str]:
        if isinstance(symbol_filter, list):
            return symbol_filter
        if self._symbols is None:
            if ALL_SYMBOLS_FILE.exists():
                self._symbols = [
                    s.strip()
                    for s in ALL_SYMBOLS_FILE.read_text().splitlines()
                    if s.strip() and not s.startswith("#")
                ]
            else:
                self._symbols = []
            logger.info("Loaded %d symbols from ALL_SYMBOLS_FILE", len(self._symbols))
        if symbol_filter == "all" or symbol_filter is None:
            return self._symbols
        if symbol_filter == "indices":
            return INDICES
        if symbol_filter == "etf_only":
            return self._symbols
        if symbol_filter == "fund_only":
            return self._get_fund_codes()
        if symbol_filter == "commodity_futures":
            return COMMODITY_FUTURES_AKS_CODES
        return self._symbols

    def _stage_to_fetch_kwargs(
        self, stage, today: str, symbols_map: dict[str, list[str]]
    ) -> dict[str, Any]:
        """将 DownloadStage 转换为 DataFetcher.fetch 接受的参数"""
        stage_symbols = stage.symbols
        if isinstance(stage_symbols, str):
            stage_symbols = symbols_map.get(stage_symbols, self._symbols)
        # Apply user-specified override symbols
        if self._user_symbols is not None and stage_symbols is not None:
            filtered = [s for s in stage_symbols if s in self._user_symbols]
            stage_symbols = filtered

        start_date = self._user_start_date or stage.start_date
        end_date = self._user_end_date or stage.end_date or today

        return {
            "symbols": stage_symbols,
            "start_date": start_date,
            "end_date": end_date,
            "tables": stage.tables,
            "force": stage.force,
            "max_workers": stage.workers,
        }

    def download(
        self,
        plan_name: str = "all",
        dry_run: bool = False,
        symbols: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        workers: int | None = None,
    ) -> dict[str, Any]:
        """执行下载计划

        Args:
            plan_name: 计划名称 (daily/bulk/all)
            dry_run: 是否仅预览
            symbols: 逗号分隔的股票代码，如 "000001.SZ,600519.SH"
            start_date: 开始日期 YYYY-MM-DD
            end_date: 结束日期 YYYY-MM-DD
            workers: 覆盖默认 workers 数量

        Returns:
            下载结果统计
        """
        # Store user-specified overrides for use in _stage_to_fetch_kwargs
        self._user_symbols = set(symbols.split(",")) if symbols else None
        self._user_start_date = start_date
        self._user_end_date = end_date

        today = datetime.now().strftime("%Y-%m-%d")

        # 获取计划
        plan = get_plan(plan_name)
        if plan is None:
            available = ", ".join(PLANS.keys())
            raise ValueError(f"Unknown plan '{plan_name}'. Available: {available}")

        if dry_run:
            from .plans import preview_plan

            preview = preview_plan(plan, today)
            if self._user_symbols or self._user_start_date or self._user_end_date:
                overrides = []
                if self._user_symbols:
                    limit = min(len(self._user_symbols), 10)
                    syms_str = ", ".join(sorted(self._user_symbols)[:limit])
                    if len(self._user_symbols) > 10:
                        syms_str += f" ... ({len(self._user_symbols)} total)"
                    overrides.append(f"Symbols: {syms_str}")
                if self._user_start_date:
                    overrides.append(f"Start: {self._user_start_date}")
                if self._user_end_date:
                    overrides.append(f"End: {self._user_end_date}")
                preview += "\n  User overrides: " + "; ".join(overrides)
            print(preview)
            return {"dry_run": True, "stages": len(plan.stages)}

        # 构建 symbols 映射
        all_syms = self._get_symbols("all")
        symbols_map = {
            "all": all_syms,
            "indices": INDICES,
            "etf_only": all_syms,
            "fund_only": self._get_fund_codes(),
            "commodity_futures": COMMODITY_FUTURES_AKS_CODES,
        }

        logger.info("=" * 60)
        logger.info("Starting download plan: %s", plan.name)
        logger.info("Description: %s", plan.description)
        logger.info("Stages: %d", len(plan.stages))
        logger.info("=" * 60)

        results: dict[int, dict] = {}

        for i, stage in enumerate(plan.stages):
            kwargs = self._stage_to_fetch_kwargs(stage, today, symbols_map)

            if workers is not None:
                kwargs["max_workers"] = workers

            logger.info(
                "[Stage %d/%d] tables=%s, symbols=%s, dates=%s~%s",
                i + 1,
                len(plan.stages),
                kwargs["tables"],
                len(kwargs["symbols"]) if kwargs["symbols"] else "N/A",
                kwargs["start_date"],
                kwargs["end_date"],
            )

            stage_result = {"ok": [], "fail": []}
            # Skip stages where filtered symbols result in empty list
            # (e.g. user asks for stocks but stage is indices-only)
            if kwargs["symbols"] is not None and not kwargs["symbols"]:
                logger.info(
                    "  [SKIP] Stage %d/%d: no matching symbols (user filter)",
                    i + 1, len(plan.stages)
                )
                stage_result["ok"].extend(kwargs["tables"])
                results[i] = stage_result
                continue

            for table in kwargs["tables"]:
                try:
                    self._fetcher.fetch(
                        symbols=kwargs["symbols"],
                        start_date=kwargs["start_date"],
                        end_date=kwargs["end_date"],
                        tables=[table],
                        force=kwargs["force"],
                        max_workers=kwargs["max_workers"],
                    )
                    stage_result["ok"].append(table)
                    logger.info("  [OK] %s", table)
                except Exception as e:
                    stage_result["fail"].append({"table": table, "error": str(e)})
                    logger.error("  [FAIL] %s: %s", table, e)

            results[i] = stage_result

        total_ok = sum(len(r["ok"]) for r in results.values())
        total_fail = sum(len(r["fail"]) for r in results.values())

        logger.info("=" * 60)
        logger.info("Download complete: %d ok, %d fail", total_ok, total_fail)

        if plan.name == "daily":
            logger.info("Post-processing: computing index valuation...")
            try:
                compute_index_valuation(end=today)
            except Exception:
                logger.exception("Index valuation computation failed")

        return {
            "plan": plan.name,
            "stages": len(plan.stages),
            "ok": total_ok,
            "fail": total_fail,
            "details": results,
        }


def sync(
    plan: str = "all",
    dry_run: bool = False,
    symbols: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """快捷函数：同步数据

    Usage:
        from analysis_v2.data_download.downloader import sync
        result = sync("daily")           # 下载每日数据
        result = sync("bulk", workers=4)  # 下载批量数据，4并发
    """
    downloader = DataDownloader()
    return downloader.download(plan, dry_run=dry_run, symbols=symbols, start_date=start_date, end_date=end_date, workers=workers)
