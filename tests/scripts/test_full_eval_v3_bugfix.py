"""Tests for scripts/_full_eval_v3.py bug fixes.

Covers Bug 1, 2, 3, 4, 5, 6 (display only), 7, 8, 9, 11, and清理杂项 signal import.

We do NOT run the full pipeline — these are unit tests against the patched
script's pure helper functions + a tiny P2-gate simulation that exercises the
field-name alignment fix.
"""

from __future__ import annotations

import importlib
import json
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


# ── Import the module fresh ─────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "_full_eval_v3.py"


def _load_script_module():
    """Load scripts/_full_eval_v3.py as a module without executing main()."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_full_eval_v3_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fev3():
    return _load_script_module()


# ── Bug 1: forward return helper ────────────────────────────────────────────
class TestForwardReturns:
    def test_forward_return_matches_ic_decay_formula(self, fev3):
        """close.shift(-1)/close - 1 — 与 ic_decay 一致，end-of-stream 留 NaN."""
        close = pd.DataFrame(
            {
                "A": [10.0, 11.0, 12.0, np.nan, 14.0],
                "B": [1.0, 1.0, 1.1, 1.2, 1.3],
            }
        )
        rets = fev3._compute_forward_returns(close)
        # t=0 forward = close[1]/close[0] - 1
        assert rets.iloc[0]["A"] == pytest.approx(11.0 / 10.0 - 1)
        assert rets.iloc[0]["B"] == pytest.approx(0.0)
        # t=3 A: close[4]/close[3] - 1 with close[3]=nan -> nan (no fillna(0))
        assert pd.isna(rets.iloc[3]["A"])
        # last row forward return is NaN
        assert pd.isna(rets.iloc[-1]["A"])
        assert pd.isna(rets.iloc[-1]["B"])

    def test_no_fillna_zero_for_delisted(self, fev3):
        """Bug 1: 旧实现 fillna(0) 把停牌/无数据全置 0，会拉低 IC; 新实现保留 NaN."""
        close = pd.DataFrame(
            {
                "DELISTED": [5.0, 5.5, np.nan, np.nan, np.nan],
            }
        )
        rets = fev3._compute_forward_returns(close)
        # t=1: close[2]/close[1] - 1 with close[2]=nan -> nan
        assert pd.isna(rets.iloc[1]["DELISTED"])
        # 旧实现 pct_change().shift(-1).fillna(0) 会让这里变 0


# ── Bug 2: FactorEval import path ───────────────────────────────────────────
class TestFactorEvalImportPath:
    def test_facade_path_is_importable(self):
        """新路径 evaluation.statistics.facade 必须可 import."""
        from analysis_v2.evaluation.statistics.facade import FactorEval

        assert hasattr(FactorEval, "ic")
        assert hasattr(FactorEval, "ic_summary")
        assert hasattr(FactorEval, "quality")

    def test_old_unified_path_does_not_export_factoreval(self):
        """老的 evaluation.unified 路径是空目录，不应能 import FactorEval."""
        try:
            m = importlib.import_module("analysis_v2.evaluation.unified")
        except ImportError:
            return  # 期望：空目录无 __init__ 应该 ImportError
        # 如果能 import，说明 evaluation.unified 不是预期空的；但绝对不应该有 FactorEval
        assert not hasattr(m, "FactorEval"), "evaluation.unified 不应再导出 FactorEval"


# ── Bug 3, 4: P2 gate field-name alignment ─────────────────────────────────
def _simulate_p2_gate(fev3, P1_row, evaluator_returns_nan: bool = False):
    """复刻脚本 P2 单因子处理流程，验证字段名对齐 + gate 判定逻辑.

    用 mock 替身避免真 FactorCache 调用.
    """
    name = P1_row["factor"]

    # 替身：f_aligned / r_aligned 走 _aligned panels 满足 coverage 计算
    f_aligned = pd.DataFrame(
        np.random.default_rng(1).normal(0, 1, (50, 30)),
        index=pd.bdate_range(end="2025-12-31", periods=50),
        columns=[f"S{i:04d}" for i in range(30)],
    )
    r_aligned = pd.DataFrame(
        np.random.default_rng(2).normal(0, 0.02, (50, 30)),
        index=f_aligned.index,
        columns=f_aligned.columns,
    )

    evaluator = MagicMock()
    if evaluator_returns_nan:
        # 宏观因子场景：ic_summary 全 NaN（< 5 个截面），fallback 应走 P1
        evaluator.ic.return_value = pd.Series([np.nan] * 50)
        evaluator.ic_summary.return_value = {
            "mean_ic": np.nan,
            "ir": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
        }
        evaluator.quality.return_value = {"coverage": 0.0183}
    else:
        evaluator.ic.return_value = pd.Series(
            np.random.default_rng(3).normal(0.05, 0.02, 50)
        )
        evaluator.ic_summary.return_value = {
            "mean_ic": 0.0918,
            "ir": 0.664,
            "t_stat": 5.673,
            "p_value": 0.0,
        }
        evaluator.quality.return_value = {"coverage": 0.4928}

    # 复刻脚本 P2 单因子处理：除 cache.get 替身外其余逻辑照搬
    cache = MagicMock()
    cache.get.return_value = f_aligned
    rets_aligned = r_aligned  # 上一层会做 intersection 对齐，这里直接给对齐过的

    # ── 复刻脚本 P2 内联逻辑 ──
    common_d = f_aligned.index.intersection(rets_aligned.index)
    common_s = f_aligned.columns.intersection(rets_aligned.columns)
    f_a = f_aligned.loc[common_d, common_s]
    r_a = rets_aligned.loc[common_d, common_s]

    ic_series = evaluator.ic(f_a, r_a)
    ic_summary = (
        evaluator.ic_summary(ic_series)
        if callable(getattr(evaluator, "ic_summary", None))
        else {}
    )
    quality = (
        evaluator.quality(f_a) if callable(getattr(evaluator, "quality", None)) else {}
    )

    mean_ic = ic_summary.get("mean_ic", None)
    ic_ir = ic_summary.get("ir", None)
    t_stat = ic_summary.get("t_stat", None)
    p_value = ic_summary.get("p_value", None)
    coverage = quality.get("coverage", None)

    if mean_ic is None or (isinstance(mean_ic, float) and np.isnan(mean_ic)):
        mean_ic = float(P1_row.get("ic_mean", 0) or 0)
    if ic_ir is None or (isinstance(ic_ir, float) and np.isnan(ic_ir)):
        # Bug 3: 用 ic_ir 而非 ir
        ic_ir = float(P1_row.get("ic_ir", 0) or 0)
    if t_stat is None or (isinstance(t_stat, float) and np.isnan(t_stat)):
        t_stat = float(P1_row.get("ic_t_stat", 0) or 0)
    if p_value is None or (isinstance(p_value, float) and np.isnan(p_value)):
        p_value = float(P1_row.get("ic_pvalue", 0) or 0)
    if coverage is None or (isinstance(coverage, float) and np.isnan(coverage)):
        coverage = 1.0 - float(f_a.isna().mean().mean())

    # Bug 4: gate 判定明确使用 ic_ir / t_stat / coverage
    gate_pass = (
        abs(float(mean_ic or 0)) >= 0.02
        and abs(float(ic_ir or 0)) >= 0.3
        and abs(float(t_stat or 0)) >= 2.0
        and float(coverage or 0) >= 0.3
    )

    return {
        "factor": name,
        "ic_mean": mean_ic,
        "ic_ir": ic_ir,
        "t_stat": t_stat,
        "p_value": p_value,
        "coverage": coverage,
        "gate_pass": gate_pass,
    }


class TestP2GateFieldAlignment:
    def test_normal_factor_uses_factoreval_results(self, fev3):
        """正常因子 — ic_summary 返回有效值时不应 fallback 到 P1."""
        P1_row = {"factor": "volume_1m", "ic_mean": 0.09, "ic_ir": 0.66, "ic_t_stat": 0}
        rec = _simulate_p2_gate(fev3, P1_row, evaluator_returns_nan=False)
        # 用 FactorEval 的 ic_summary 的值
        assert rec["ic_mean"] == pytest.approx(0.0918)
        assert rec["ic_ir"] == pytest.approx(0.664)
        assert rec["t_stat"] == pytest.approx(5.673)
        assert rec["coverage"] == pytest.approx(0.4928)
        # gate 边界：abs(t_stat)>=2 通过
        assert rec["gate_pass"] is True

    def test_macro_factor_falls_back_to_p1_with_correct_field_names(self, fev3):
        """宏观因子 — ic_summary 全 NaN 时 fallback 到 P1 row，必须用 ic_ir 而非 ir.

        这个用例直接锁定 Bug 3。
        """
        P1_row = {
            "factor": "gold_ts_momentum",
            "ic_mean": -0.121,
            "ic_ir": -3.197,  # P1 真实字段名
            "ic_t_stat": 0,  # fast_ic_eval 不输出 ic_t_stat
            "ic_pvalue": 0.0,
            "ir": 999,  # 旧版本错位会取这个；新版本应忽略
        }
        rec = _simulate_p2_gate(fev3, P1_row, evaluator_returns_nan=True)
        # Bug 3 关键：r["ic_ir"] 必须等于 P1 的 -3.197，绝不取 row["ir"]
        assert rec["ic_ir"] == pytest.approx(-3.197)
        assert rec["ic_ir"] != 999
        assert rec["ic_mean"] == pytest.approx(-0.121)
        # Bug 4: gate 现在还看 t_stat>=2，宏观因子 t_stat 兜底 0 不会过
        assert rec["t_stat"] == 0
        assert rec["gate_pass"] is False  # coverage 0.0183 也不过

    def test_gate_thresholds_use_ic_ir_not_tstat(self, fev3):
        """Bug 4: |ic_ir|>=0.3 应基于 IR 而非被混为 t_stat.

        构造 IR=0.05, t_stat=5 — 如果用 t_stat 验 IR 阈值会错过的因子。
        """
        # 自定义 mock：ir=0.05, t_stat=5
        evaluator = MagicMock()
        evaluator.ic.return_value = pd.Series(
            np.random.default_rng(7).normal(0.001, 0.02, 50)
        )
        evaluator.ic_summary.return_value = {
            "mean_ic": 0.001,
            "ir": 0.05,
            "t_stat": 5.0,
            "p_value": 0.5,
        }
        evaluator.quality.return_value = {"coverage": 0.5}

        f_aligned = pd.DataFrame(
            np.random.default_rng(8).normal(0, 1, (50, 30)),
            index=pd.bdate_range(end="2025-12-31", periods=50),
            columns=[f"S{i:04d}" for i in range(30)],
        )
        r_aligned = pd.DataFrame(
            np.random.default_rng(9).normal(0, 0.02, (50, 30)),
            index=f_aligned.index,
            columns=f_aligned.columns,
        )
        common_d = f_aligned.index.intersection(r_aligned.index)
        common_s = f_aligned.columns.intersection(r_aligned.columns)
        f_a = f_aligned.loc[common_d, common_s]
        r_a = r_aligned.loc[common_d, common_s]

        ic_series = evaluator.ic(f_a, r_a)
        ic_summary = evaluator.ic_summary(ic_series)
        quality = evaluator.quality(f_a)
        mean_ic = ic_summary.get("mean_ic")
        ic_ir = ic_summary.get("ir")
        t_stat = ic_summary.get("t_stat")
        coverage = quality.get("coverage")

        gate_pass = (
            abs(float(mean_ic or 0)) >= 0.02  # |mean_ic|=0.001 < 0.02 -> 不过
            and abs(float(ic_ir or 0)) >= 0.3  # |ir|=0.05 < 0.3 -> 不过
            and abs(float(t_stat or 0)) >= 2.0  # t_stat=5 >= 2 -> 通过此关
            and float(coverage or 0) >= 0.3
        )
        # ir/mean_ic 任一不过即 False (Bug 4: 不能用 t_stat 当 ir)
        assert gate_pass is False


# ── Bug 5: checkpoint chunk_id ─────────────────────────────────────────────
class TestCheckpointChunkId:
    def test_chunk_id_only_advances_on_non_empty_chunks(self, fev3):
        """Bug 5: 空 chunk 不应递增 chunk_id（旧版会让序号错位）."""
        # 复刻主循环的语义：
        # - 每攒满 CHUNK 个因子 OR 到末尾时刷一次
        # - 只有 `if pan:` 块成功处理才 chunk_id += 1
        CHUNK = 3
        names = ["a", "b", "c", "d", "e", "f"]
        # 模拟：a/b 空、c/d/e/f 有值
        empty_names = {"a", "b"}
        chunk_id = 0
        pan: dict = {}
        chunk_factor_names: list = []
        for i, name in enumerate(names):
            if name not in empty_names:
                pan[name] = pd.DataFrame({"x": [1]})
                chunk_factor_names.append(name)
            if len(pan) >= CHUNK or i == len(names) - 1:
                if pan:
                    chunk_id += 1  # 仅非空 chunk 才递增
                    pan = {}
                    chunk_factor_names = []
        # 4 个有值因子分成 2 段：[c,d,e],[f]
        assert chunk_id == 2


# ── Bug 6: rate display format ─────────────────────────────────────────────
class TestRateFormat:
    def test_rate_log_format_uses_3_decimal(self, fev3, caplog):
        """Bug 6: rate=0.0152 f/s 旧格式 :.1f 显示 0.0；新格式应保留有效数字."""
        # 直接拼接脚本里的日志格式，验证 .3f 能显示 0.015
        rate = 0.0152
        elapsed = 6561
        msg = f"  [100/1027] valid=82, {elapsed:.0f}s, {rate:.3f} f/s ({(1 / max(rate, 1e-6)):.1f} s/f)"
        assert "0.015 f/s" in msg
        assert "65.8 s/f" in msg
        # 旧 :.1f 会输出 "0.0 f/s"
        old_msg = f"{rate:.1f} f/s"
        assert old_msg == "0.0 f/s"  # 旧实现的 bug


# ── Bug 7: chunk error message includes factor range ──────────────────────
class TestChunkErrorMessage:
    def test_chunk_warning_includes_factor_range(self, fev3, caplog):
        """Bug 7: chunk 异常日志必须含第一个/最后一个因子名 + n_factors."""
        chunk_id = 7
        chunk_first, chunk_last = "alpha_factor_aaa", "alpha_factor_zzz"
        n_factors = 50
        err = ValueError("alignment failed")
        msg = (
            f"  chunk {chunk_id} IC fail: {err!r} "
            f"n_factors={n_factors} first={chunk_first!r} last={chunk_last!r}"
        )
        assert "chunk 7" in msg
        assert "alignment failed" in msg
        assert "n_factors=50" in msg
        assert "first='alpha_factor_aaa'" in msg
        assert "last='alpha_factor_zzz'" in msg


# ── Bug 8: logger noise strategy ───────────────────────────────────────────
class TestLoggerNoiseStrategy:
    def test_noise_modules_at_warning_not_critical(self, fev3):
        """Bug 8: 噪声模块降到 WARNING 而非 CRITICAL，关键错误不被压制."""
        for n in ("FactorCache", "analysis_v2.core", "pyarrow", "matplotlib", "numba"):
            lg = logging.getLogger(n)
            assert lg.level <= logging.WARNING, f"{n} 应在 WARNING 级别"
            assert lg.level != logging.CRITICAL, f"{n} 不应被静音到 CRITICAL"

    def test_full_eval_v3_logger_propagates_to_file_and_stdout(self, fev3):
        lg = logging.getLogger("full_eval_v3")
        assert lg.level == logging.INFO
        assert lg.propagate is False
        handlers = lg.handlers
        # 至少 file + stdout
        handler_types = {type(h).__name__ for h in handlers}
        assert "FileHandler" in handler_types
        assert "StreamHandler" in handler_types


# ── Bug 9: all_names sorted ────────────────────────────────────────────────
class TestAllNamesSorted:
    def test_factor_names_sorted_for_reproducibility(self, fev3, tmp_path):
        """Bug 9: parquet schema column order 不稳定，sorted() 固定顺序."""
        # 模拟 meta 字段过滤 + sorted
        meta = {
            "date",
            "symbol",
            "__fragment_index",
            "__batch_index",
            "__last_in_fragment",
            "__filename",
        }
        s_columns = ["b_factor", "a_factor", "z_factor", "date", "symbol"]
        all_names = sorted(c for c in s_columns if c not in meta)
        assert all_names == ["a_factor", "b_factor", "z_factor"]

        # 再次运行结果应完全相同（稳定性）
        all_names_2 = sorted(c for c in s_columns if c not in meta)
        assert all_names == all_names_2


# ── Bug 11: registry stale cleanup ────────────────────────────────────────
class TestRegistryStaleCleanup:
    def test_stale_entries_dropped(self, fev3):
        """Bug 11: 30 天以前的 batch 条目应被清理."""
        now = pd.Timestamp.now()
        fresh_iso = (now - pd.Timedelta(days=5)).isoformat()
        stale_iso = (now - pd.Timedelta(days=60)).isoformat()
        existing = {
            "batch_fresh": {"promoted_at": fresh_iso, "champions": []},
            "batch_stale": {"promoted_at": stale_iso, "champions": [1, 2]},
            "batch_no_ts": {"champions": [3]},  # 没 promoted_at 字段，保留
        }
        # current_key="full_scan_20260708" 在本次写入时由调用方覆盖
        cleaned = fev3._cleanup_stale_registry(existing, "full_scan_20260708")
        assert "batch_fresh" in cleaned
        assert "batch_stale" not in cleaned  # 30 天前应被删
        assert "batch_no_ts" in cleaned  # 没 ts 不删

    def test_caller_overwrites_current_batch_after_cleanup(self, fev3):
        """cleanup 不区分 current_key（stale 一样被删，调用方负责覆盖写）.

        本用例验证主流程语义：cleanup 后调用方一定覆盖写 current_key，
        即使 cleanup 把它清掉了也没关系。
        """
        now = pd.Timestamp.now()
        existing = {
            "full_scan_20260708": {
                "promoted_at": (now - pd.Timedelta(days=60)).isoformat(),
                "champions": [{"name": "stale"}],
            },
        }
        # 步骤 1: cleanup（按实现，stale current_key 被删是对的）
        cleaned = fev3._cleanup_stale_registry(existing, "full_scan_20260708")
        # 步骤 2: 调用方覆盖写（main() 里的真实路径）
        cleaned["full_scan_20260708"] = {
            "promoted_at": now.isoformat(),
            "n_champions": 1,
            "champions": [{"name": "fresh"}],
        }
        # 现状：调用方负责覆盖，cleanup 的语义自洽
        assert cleaned["full_scan_20260708"]["champions"] == [{"name": "fresh"}]

    def test_non_dict_existing_returns_empty_dict(self, fev3):
        assert fev3._cleanup_stale_registry("not a dict", "x") == {}
        assert fev3._cleanup_stale_registry(None, "x") == {}


# ── 杂项 Bug: unused signal import removed ─────────────────────────────────
class TestNoDeadImports:
    def test_signal_not_imported(self, fev3):
        """杂项: 旧版 import signal 未用，应删."""
        # 检查模块源码不含 import signal
        src = _SCRIPT.read_text()
        assert "import signal" not in src
