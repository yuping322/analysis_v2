"""Regression test for cron_consensus_snapshots.py — Bug 2026-07-31.

Bug: cron 写入路径与下游 consensus_revision.py 读取路径不一致
- cron 之前写到: ``data_cache/market_data/daily/consensus_snapshots/`` (硬编码)
- 下游消费:      ``data_cache/consensus_snapshots/`` (CONSENSUS_SNAPSHOT_DIR 常量)

修复: cron 现在通过 import ``CONSENSUS_SNAPSHOT_DIR`` 写入, 写文件名也从
``data.parquet`` 改为 ``analyst_forecast.parquet`` (与
``ConsensusSnapshotDownloader`` 一致, 同时满足
``factors/consensus_revision.py::_load_consensus_snapshot`` 的读取路径)。

本测试锁住:
  1. cron 模块导入时 CS_DIR 等于 CONSENSUS_SNAPSHOT_DIR (而非硬编码)
  2. download_date() 写出的文件名为 analyst_forecast.parquet
  3. 与 ConsensusSnapshotDownloader 写到同一根目录
  4. cron 源码中 CS_DIR 赋值语句不再使用旧硬编码路径
"""

from __future__ import annotations

import importlib.util
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CRON_PATH = REPO_ROOT / "scripts" / "research_eval" / "cron_consensus_snapshots.py"


def _load_cron_module():
    """Load cron_consensus_snapshots.py as a module."""
    spec = importlib.util.spec_from_file_location("cron_consensus_snapshots", CRON_PATH)
    assert spec is not None, f"failed to load {CRON_PATH}"
    assert spec.loader is not None, f"loader missing for {CRON_PATH}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cron_writes_to_consensus_snapshot_dir_constant():
    """B1 fix: CS_DIR must equal CONSENSUS_SNAPSHOT_DIR, not a hardcoded subpath."""
    from analysis_v2.core.config import CONSENSUS_SNAPSHOT_DIR

    mod = _load_cron_module()
    assert Path(mod.CS_DIR).resolve() == Path(CONSENSUS_SNAPSHOT_DIR).resolve(), (
        f"cron CS_DIR = {mod.CS_DIR} but CONSENSUS_SNAPSHOT_DIR = {CONSENSUS_SNAPSHOT_DIR}. "
        "B1 regression: cron must NOT hardcode a different path."
    )


def test_cron_uses_analyst_forecast_filename():
    """文件名必须与 ConsensusSnapshotDownloader / factors/consensus_revision.py 一致。"""
    mod = _load_cron_module()
    assert mod._SNAPSHOT_FILENAME == "analyst_forecast.parquet", (
        f"cron _SNAPSHOT_FILENAME = {mod._SNAPSHOT_FILENAME!r}, "
        "expected 'analyst_forecast.parquet' (matches consensus_revision.py reader)."
    )


def test_download_date_writes_under_constant_path(tmp_path, monkeypatch):
    """端到端: 模拟 fetch → 写文件 → 路径就是 CONSENSUS_SNAPSHOT_DIR/<date>/analyst_forecast.parquet。"""
    from analysis_v2.core import config as cfg

    # 把 CONSENSUS_SNAPSHOT_DIR 重定向到 tmp_path
    monkeypatch.setattr(cfg, "CONSENSUS_SNAPSHOT_DIR", tmp_path)

    mod = _load_cron_module()
    # 同样把 mod.CS_DIR 重新拉到当前 path (模块顶部 import 时已固化)
    monkeypatch.setattr(mod, "CS_DIR", tmp_path)

    # 给 _fetch_analyst 打桩, 返回一行已按 schema 归一化的 df。
    # 备注: rename (中文->英文) 写在 _fetch_analyst 函数体里, 这里打桩绕过它,
    #       因此提供下游期望的列名 (symbol/eps_mean/...) 而不是 akshare 中文原列名。
    #       关注点: 路径/文件名, 不是 rename。
    sample = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "eps_mean": [1.0],
            "eps_min": [0.9],
            "eps_max": [1.1],
            "num_analysts": [10],
        }
    )
    monkeypatch.setattr(mod, "_fetch_analyst", lambda: sample)

    out = mod.download_date(date(2026, 7, 30), force=True)
    assert out is True

    expected = tmp_path / "date=2026-07-30" / "analyst_forecast.parquet"
    assert expected.exists(), f"expected file {expected} not written"

    df = pd.read_parquet(expected)
    # download_date 内部会补 date 和 _source 列
    assert "symbol" in df.columns
    assert "date" in df.columns
    assert "_source" in df.columns
    assert df.loc[0, "symbol"] == "000001.SZ"


def test_cron_does_not_assign_legacy_path():
    """B1 防回归: cron 源码中 CS_DIR 赋值语句不得再使用旧硬编码路径。

    只扫描赋值语句, 允许 docstring/注释里保留历史引用。
    """
    src = CRON_PATH.read_text(encoding="utf-8")
    # 匹配 ``CS_DIR = ...data_cache/market_data/daily/consensus_snapshots...``
    pattern = re.compile(
        r"^\s*CS_DIR\s*=\s*[^\n]*data_cache/market_data/daily/consensus_snapshots",
        re.MULTILINE,
    )
    matches = pattern.findall(src)
    assert not matches, (
        f"cron CS_DIR 赋值仍引用旧硬编码路径: {matches!r}. "
        "B1 regression: must import CONSENSUS_SNAPSHOT_DIR from analysis_v2.core.config."
    )
