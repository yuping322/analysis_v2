"""ST 过滤模块 — PIT-aware ST/退市标的硬过滤.

数据源:
  - data_cache/market_data/meta/st_history/st_history.parquet (current snapshot)
  - data_cache/market_data/meta/st_history/date=YYYY-MM-DD/data.parquet (PIT snapshots)

PIT 行为:
  - 给定 date, 找 <= date 的最近一份 snapshot
  - 若所有 snapshot 都 > date: 视为"该日之前无 ST 标记数据", 返回空集 (不排除任何标的)
  - 若 date >= 最新 snapshot: 用最新 snapshot
  - 若 date < 最旧 snapshot: 返回空集 (历史无 PIT 数据)

决策门 (v3 §2.3 M3):
  - KEEP: 加 ST 后 w05 Sharpe >= 0.0 + 其它窗 Δ ≥ -0.1
  - NO-OP: w05 改善但其它窗口退化 >= -0.1, 不引入
  - NO-GO: w05 不改善 (说明 w05 弱窗不是 ST 引起的)

注意 (本仓库当前 PIT 局限):
  - 仅 2026-05-08 / 05-11 / 05-12 三份 snapshot, 历史回测 (2014-2024) 无 PIT 数据
  - 该模块在历史区间会 silently return 空集, 即等同无过滤
  - 未来接入 `data sync daily --categories st_history` 后 PIT 完整
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR as _MARKET_DATA_DIR

DEFAULT_ROOT = _MARKET_DATA_DIR / "meta" / "st_history"


class STFilter:
    """PIT-aware ST/退市标的过滤器 (只读缓存).

    Usage:
        f = STFilter()
        f.is_st("000010.SZ", pd.Timestamp("2026-05-12"))  # True / False
        f.st_set_for_date(pd.Timestamp("2026-05-12"))       # set[str]
    """

    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root)
        self._snapshots: dict[pd.Timestamp, set[str]] = {}
        self._sorted_dates: list[pd.Timestamp] = []
        self._load_snapshots()

    def _load_snapshots(self) -> None:
        """Load all PIT snapshots into memory (sorted by date)."""
        if not self.root.exists():
            return

        # 1) st_history.parquet (current snapshot, no date partition)
        cur_path = self.root / "st_history.parquet"
        if cur_path.exists():
            try:
                df = pd.read_parquet(cur_path)
                # Use today as the snapshot date (treat as "latest known state")
                snap_date = pd.Timestamp.today().normalize()
                st_set = set(df["symbol"].astype(str))
                self._snapshots[snap_date] = st_set
            except Exception:
                pass

        # 1b) Coarse *.parquet files with embedded date column
        for f in sorted(self.root.glob("*.parquet")):
            if f.name == "current.parquet" or f.name.endswith(".tmp"):
                continue
            try:
                df = pd.read_parquet(f)
                if df.empty or "symbol" not in df.columns:
                    continue
                if "date" in df.columns:
                    df["_snap"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
                    for snap_date, grp in df.dropna(subset=["_snap"]).groupby("_snap"):
                        if "is_st" in grp.columns:
                            st_set = set(grp.loc[grp["is_st"] == True, "symbol"].astype(str))  # noqa: E712
                        else:
                            st_set = set(grp["symbol"].astype(str))
                        self._snapshots[pd.Timestamp(snap_date)] = st_set
                else:
                    snap_date = pd.Timestamp.today().normalize()
                    st_set = set(df["symbol"].astype(str))
                    self._snapshots[snap_date] = st_set
            except Exception:
                continue

        # 2) date=YYYY-MM-DD/data.parquet partitions
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or not d.name.startswith("date="):
                continue
            date_str = d.name.replace("date=", "")
            try:
                snap_date = pd.Timestamp(date_str)
            except Exception:
                continue
            data_path = d / "data.parquet"
            if not data_path.exists():
                continue
            try:
                df = pd.read_parquet(data_path)
                if "is_st" in df.columns:
                    st_set = set(df.loc[df["is_st"] == True, "symbol"].astype(str))  # noqa: E712
                else:
                    st_set = set(df["symbol"].astype(str))
                self._snapshots[snap_date] = st_set
            except Exception:
                continue

        self._sorted_dates = sorted(self._snapshots.keys())

    def is_st(self, symbol: str, date: pd.Timestamp) -> bool:
        """Return True iff `symbol` is in the most-recent ST snapshot <= `date`."""
        ts = pd.Timestamp(date).normalize()
        snap = self._find_snapshot(ts)
        if snap is None:
            return False
        return str(symbol) in self._snapshots[snap]

    def st_set_for_date(self, date: pd.Timestamp) -> set[str]:
        """Return ST symbol set for `date` (PIT: most-recent snapshot <= date)."""
        ts = pd.Timestamp(date).normalize()
        snap = self._find_snapshot(ts)
        if snap is None:
            return set()
        return set(self._snapshots[snap])

    def has_pit_data(self, date: pd.Timestamp) -> bool:
        """True iff PIT data exists for this date (or earlier)."""
        ts = pd.Timestamp(date).normalize()
        return self._find_snapshot(ts) is not None

    def pit_coverage(self) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        """Return (earliest, latest) snapshot dates, or (None, None)."""
        if not self._sorted_dates:
            return None, None
        return self._sorted_dates[0], self._sorted_dates[-1]

    def _find_snapshot(self, ts: pd.Timestamp) -> pd.Timestamp | None:
        if not self._sorted_dates:
            return None
        # Binary search: find largest snapshot_date <= ts
        lo, hi = 0, len(self._sorted_dates) - 1
        result = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._sorted_dates[mid] <= ts:
                result = self._sorted_dates[mid]
                lo = mid + 1
            else:
                hi = mid - 1
        return result


# Module-level convenience (lazy-loaded singleton)
_default_filter: STFilter | None = None


def _get_default() -> STFilter:
    global _default_filter
    if _default_filter is None:
        _default_filter = STFilter()
    return _default_filter


def is_st(symbol: str, date: pd.Timestamp) -> bool:
    return _get_default().is_st(symbol, date)


def st_set_for_date(date: pd.Timestamp) -> set[str]:
    return _get_default().st_set_for_date(date)
