"""P0 回归：`_write_factors_merge` 合并失败时不得覆盖真实文件。

历史缺陷：merge 抛异常时，旧代码直接拿只含本次新数据的 df 写回
`file_path`（真实目标），把已有文件里其余全部因子列静默抹掉。
修复后：合并失败改为重定向到 `_partial_*` 隔离文件，真实文件保持原样。

同时覆盖 `get_write_lock` 已切换为跨进程 FileLock（P0-4）与
`_partial_write_path` 文件名带 pid（避免同秒多进程撞名，P0-4）。
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from analysis_v2.factor_batch._phase_write import (
    _partial_write_path,
    _write_factors_merge,
)
from analysis_v2.factor_batch.types import BatchResult
from analysis_v2.core.lock import FileLock


def _existing_parquet(output_dir: str, cols: dict) -> str:
    date_dir = os.path.join(output_dir, "2025", "2025-05-06")
    os.makedirs(date_dir, exist_ok=True)
    file_path = os.path.join(date_dir, "factors_test.parquet")
    pd.DataFrame(cols).to_parquet(file_path, index=False)
    return file_path


class TestMergeFailureQuarantine:
    def test_merge_exception_does_not_overwrite_real_file(self, tmp_path, monkeypatch):
        output_dir = str(tmp_path)
        file_path = _existing_parquet(
            output_dir,
            {
                "date": ["2025-05-06", "2025-05-06"],
                "symbol": ["000001.sz", "600000.sh"],
                "old_factor_a": [1.0, 2.0],
                "old_factor_b": [3.0, 4.0],
            },
        )
        before_bytes = open(file_path, "rb").read()

        # 强制 merge 阶段抛异常（模拟 dtype 冲突 / 内存错误等不可预期故障）
        def _boom(self, *a, **kw):
            msg = "simulated merge failure"
            raise ValueError(msg)

        monkeypatch.setattr(pd.DataFrame, "merge", _boom)

        new_df = pd.DataFrame(
            {
                "date": ["2025-05-06"],
                "symbol": ["000001.sz"],
                "new_factor": [99.0],
            }
        )
        result = BatchResult()
        _write_factors_merge(
            new_df, "2025-05-06", "test", result, output_dir=output_dir
        )

        # 真实文件必须字节级未变——merge 失败绝不能碰它
        after_bytes = open(file_path, "rb").read()
        assert after_bytes == before_bytes, (
            "real factor file was mutated on merge failure"
        )

        # 原有列必须都还在
        restored = pd.read_parquet(file_path)
        assert set(restored.columns) == {
            "date",
            "symbol",
            "old_factor_a",
            "old_factor_b",
        }

        # 新数据必须落进了一个 _partial_ 隔离文件，而不是丢失
        date_dir = os.path.dirname(file_path)
        partial_files = [f for f in os.listdir(date_dir) if f.startswith("_partial_")]
        assert len(partial_files) == 1, f"expected 1 partial file, got {partial_files}"
        quarantined = pd.read_parquet(os.path.join(date_dir, partial_files[0]))
        assert "new_factor" in quarantined.columns

        # BatchResult 必须记录这次失败，不能悄无声息
        assert result.rows_written == len(new_df)
        assert any("merge failed" in w for w in result.warnings)

    def test_merge_success_still_writes_real_file(self, tmp_path):
        """健康路径不受影响：merge 成功时正常写回真实文件并保留旧列。"""
        output_dir = str(tmp_path)
        file_path = _existing_parquet(
            output_dir,
            {
                "date": ["2025-05-06"],
                "symbol": ["000001.sz"],
                "old_factor": [1.0],
            },
        )
        new_df = pd.DataFrame(
            {
                "date": ["2025-05-06"],
                "symbol": ["000001.sz"],
                "new_factor": [42.0],
            }
        )
        result = BatchResult()
        _write_factors_merge(
            new_df, "2025-05-06", "test", result, output_dir=output_dir
        )

        merged = pd.read_parquet(file_path)
        assert set(merged.columns) >= {"date", "symbol", "old_factor", "new_factor"}
        assert not result.warnings
        date_dir = os.path.dirname(file_path)
        assert not [f for f in os.listdir(date_dir) if f.startswith("_partial_")]


class TestPartialWritePathPidSuffix:
    def test_two_calls_same_second_do_not_collide(self, tmp_path):
        """秒级时间戳 + pid：同进程内快速连续调用至少不会与其他 *进程* 撞名。

        这里直接断言当前进程的 pid 出现在文件名里（跨进程撞名场景需要
        真正起第二个进程，由 test_write_merge_quarantine 之外的并发测试覆盖）。
        """
        p1 = _partial_write_path(str(tmp_path / "factors_x.parquet"))
        assert f"_{os.getpid()}.parquet" in p1


class TestGetWriteLockIsCrossProcess:
    def test_returns_file_lock_instance(self, tmp_path):
        from analysis_v2.factor_batch._pipeline_helpers import get_write_lock

        lock = get_write_lock(str(tmp_path / "factors_x.parquet"))
        assert isinstance(lock, FileLock)
        with lock:
            pass  # 能正常获取/释放
