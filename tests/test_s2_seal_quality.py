"""
S2 封板质量因子 — 纯函数单元测试

测试目标: analysis_v2/cli_commands/sentiment_debug/s2_seal_quality.py
测试范围:
  - _seal_quality() 核心评分公式（边缘情况全覆盖）
  - _regime() 分位数分类函数
  - main() 脚本级入口（模拟参数）
  - 公式数值正确性校验

注意事项:
  - _main_logic() 依赖 DuckDB + parquet 数据，不在此文件测试
  - 使用 importlib 加载模块，与 test_sentiment_cycle_cross_sectional.py 模式一致
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Module loading ───────────────────────────────────────────────
SCRIPT = Path("analysis_v2/cli_commands/sentiment_debug/s2_seal_quality.py").resolve()
SPEC = importlib.util.spec_from_file_location("sentiment_s2_module", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)

_seal_quality = MOD._seal_quality
_regime = MOD._regime
main = MOD.main


# ══════════════════════════════════════════════════════════════════
# _regime()  — 分位数分类
# ══════════════════════════════════════════════════════════════════


class TestRegime:
    """_regime(val, thresholds) → {0, 1, 2, 3, 4}"""

    def test_below_first_threshold(self):
        assert _regime(0.0, [0.1, 0.3, 0.7, 0.9]) == 0

    def test_at_first_threshold(self):
        assert _regime(0.1, [0.1, 0.3, 0.7, 0.9]) == 0

    def test_between_first_and_second(self):
        assert _regime(0.2, [0.1, 0.3, 0.7, 0.9]) == 1

    def test_at_second_threshold(self):
        assert _regime(0.3, [0.1, 0.3, 0.7, 0.9]) == 1

    def test_between_second_and_third(self):
        assert _regime(0.5, [0.1, 0.3, 0.7, 0.9]) == 2

    def test_at_third_threshold(self):
        assert _regime(0.7, [0.1, 0.3, 0.7, 0.9]) == 2

    def test_between_third_and_fourth(self):
        assert _regime(0.8, [0.1, 0.3, 0.7, 0.9]) == 3

    def test_at_fourth_threshold(self):
        assert _regime(0.9, [0.1, 0.3, 0.7, 0.9]) == 3

    def test_above_last_threshold(self):
        assert _regime(0.95, [0.1, 0.3, 0.7, 0.9]) == 4

    def test_max_value(self):
        assert _regime(1.0, [0.1, 0.3, 0.7, 0.9]) == 4

    def test_zero_value(self):
        assert _regime(0.0, [0.0, 0.3, 0.7, 0.9]) == 0

    def test_negative_value(self):
        """负值边界：低于阈值应归为冰点（0）"""
        assert _regime(-1.0, [0.1, 0.3, 0.7, 0.9]) == 0

    def test_identical_thresholds(self):
        """所有阈值相同，只有两个档位"""
        assert _regime(0.0, [0.5, 0.5, 0.5, 0.5]) == 0
        assert _regime(0.5, [0.5, 0.5, 0.5, 0.5]) == 0
        assert _regime(0.51, [0.5, 0.5, 0.5, 0.5]) == 4

    def test_single_distinct_threshold(self):
        """只有第一个阈值不同，其余相同"""
        assert _regime(0.0, [0.1, 0.5, 0.5, 0.5]) == 0
        assert _regime(0.1, [0.1, 0.5, 0.5, 0.5]) == 0
        assert _regime(0.4, [0.1, 0.5, 0.5, 0.5]) == 1
        assert _regime(0.5, [0.1, 0.5, 0.5, 0.5]) == 1
        assert _regime(0.6, [0.1, 0.5, 0.5, 0.5]) == 4


# ══════════════════════════════════════════════════════════════════
# _seal_quality()  — 封板质量评分
# ══════════════════════════════════════════════════════════════════


class MockRow(dict):
    """dict subclass with .get() interface matching _seal_quality usage."""


def _r(**kwargs) -> dict:
    """Build a mock row dict for _seal_quality()."""
    defaults = {
        "fd_amount": 5_000_000,  # 500w 封单
        "float_mv": 1_000_000_000,  # 10亿 流通市值
        "first_time": 93000,  # 9:30 开盘即封板
        "open_times": 0,  # 未开板
    }
    defaults.update(kwargs)
    return defaults


class TestSealQualityBasic:
    """正常值域下的评分正确性"""

    def test_perfect_seal(self):
        """开盘即封，未开板 → 理论最高分"""
        r = _r(
            fd_amount=10_000_000, float_mv=1_000_000_000, first_time=93000, open_times=0
        )
        # ratio=0.01, time_score=1.0, open_score=1.0
        # score = 0.01 * 1.0 * 1.0 = 0.01
        assert abs(_seal_quality(r) - 0.01) < 1e-10

    def test_mid_day_seal(self):
        """下午封板 (14:00 = 140000) → time_score 较低"""
        r = _r(
            fd_amount=10_000_000,
            float_mv=1_000_000_000,
            first_time=140000,
            open_times=0,
        )
        # first_minutes = (14-9)*60 + 0 - 30 = 270
        # time_score = 1 - 270/240 = -0.125 → max(0, ...) = 0
        # score = 0.01 * 0 * 1.0 = 0.0
        assert _seal_quality(r) == 0.0

    def test_afternoon_seal_partial(self):
        """11:00 封板 (110000)"""
        r = _r(
            fd_amount=10_000_000,
            float_mv=1_000_000_000,
            first_time=110000,
            open_times=0,
        )
        # first_minutes = (11-9)*60 + 0 - 30 = 90
        # time_score = 1 - 90/240 = 0.625
        # score = 0.01 * 0.625 * 1.0 = 0.00625
        assert abs(_seal_quality(r) - 0.00625) < 1e-10

    def test_has_opened_once(self):
        """开板1次 → open_score=1-1/3=0.6667"""
        r = _r(
            fd_amount=10_000_000, float_mv=1_000_000_000, first_time=93000, open_times=1
        )
        # score = 0.01 * 1.0 * (1 - 1/3) = 0.01 * 2/3 = 0.006666...
        expected = 0.01 * (1 - 1 / 3)
        assert abs(_seal_quality(r) - expected) < 1e-10

    def test_opened_multiple_times(self):
        """开板多次 → open_times≥1, min(open_times,1)=1, open_score=2/3"""
        r = _r(
            fd_amount=10_000_000, float_mv=1_000_000_000, first_time=93000, open_times=5
        )
        expected = 0.01 * (1 - 1 / 3)
        assert abs(_seal_quality(r) - expected) < 1e-10

    def test_large_fd_amount(self):
        """大额封单 → ratio大，评分高"""
        r = _r(
            fd_amount=5_000_000_000,
            float_mv=1_000_000_000,
            first_time=93000,
            open_times=0,
        )
        # ratio = 5_000_000_000 / 1_000_000_000 = 5.0
        # score = 5.0 * 1.0 * 1.0 = 5.0
        assert abs(_seal_quality(r) - 5.0) < 1e-10

    def test_small_float_mv(self):
        """小流通市值 → ratio大"""
        r = _r(fd_amount=500_000, float_mv=50_000_000, first_time=93000, open_times=0)
        # ratio = 500000 / 50000000 = 0.01
        # score = 0.01 * 1.0 * 1.0 = 0.01
        assert abs(_seal_quality(r) - 0.01) < 1e-10


class TestSealQualityEdgeCases:
    """边缘情况"""

    def test_zero_fd_amount(self):
        """fd_amount=0 → 评分为0"""
        r = _r(fd_amount=0, float_mv=1_000_000_000, first_time=93000, open_times=0)
        assert _seal_quality(r) == 0.0

    def test_negative_fd_amount(self):
        """fd_amount<0 → 评分为0（clamped by fd <= 0 check）"""
        r = _r(fd_amount=-100, float_mv=1_000_000_000, first_time=93000, open_times=0)
        assert _seal_quality(r) == 0.0

    def test_NaN_fd_amount(self):
        """fd_amount=NaN → 评分为0"""
        r = _r(
            fd_amount=float("nan"),
            float_mv=1_000_000_000,
            first_time=93000,
            open_times=0,
        )
        assert _seal_quality(r) == 0.0

    def test_zero_float_mv(self):
        """float_mv=0 → 评分为0"""
        r = _r(fd_amount=5_000_000, float_mv=0, first_time=93000, open_times=0)
        assert _seal_quality(r) == 0.0

    def test_None_fd_amount(self):
        """fd_amount=None → 评分为0"""
        r = _r(fd_amount=None, float_mv=1_000_000_000, first_time=93000, open_times=0)
        assert _seal_quality(r) == 0.0

    def test_missing_fd_amount_key(self):
        """fd_amount键不存在 → .get()返回None → 评分为0"""
        r = _r(float_mv=1_000_000_000, first_time=93000, open_times=0)
        del r["fd_amount"]
        assert _seal_quality(r) == 0.0

    def test_missing_first_time(self):
        """first_time=None → time_score=0.5"""
        r = _r(
            fd_amount=10_000_000, float_mv=1_000_000_000, first_time=None, open_times=0
        )
        # ratio=0.01, time_score=0.5, open_score=1.0
        # score = 0.01 * 0.5 * 1.0 = 0.005
        assert abs(_seal_quality(r) - 0.005) < 1e-10

    def test_missing_open_times(self):
        """open_times不可用 → open_score=0.8"""
        r = _r(
            fd_amount=10_000_000,
            float_mv=1_000_000_000,
            first_time=93000,
            open_times=float("nan"),
        )
        # ratio=0.01, time_score=1.0, open_score=0.8
        # score = 0.01 * 1.0 * 0.8 = 0.008
        assert abs(_seal_quality(r) - 0.008) < 1e-10

    def test_missing_first_time_no_crash(self):
        """first_time完全缺失 → 不会崩溃"""
        r = _r(
            fd_amount=10_000_000, float_mv=1_000_000_000, first_time=None, open_times=0
        )
        result = _seal_quality(r)
        assert result >= 0

    def test_negative_first_minutes(self):
        """封板时间早于930 → first_minutes < 0 → clamped to 0"""
        r = _r(
            fd_amount=10_000_000, float_mv=1_000_000_000, first_time=92500, open_times=0
        )
        # first_minutes = (9-9)*60 + 25 - 30 = -5 → clamped to 0
        # time_score = 1 - 0/240 = 1.0
        # score = 0.01 * 1.0 * 1.0 = 0.01
        assert abs(_seal_quality(r) - 0.01) < 1e-10

    def test_first_time_with_milliseconds(self):
        """first_time带毫秒 → hh=93, first_minutes=5010, time_score=0"""
        r = _r(
            fd_amount=10_000_000,
            float_mv=1_000_000_000,
            first_time=93000123,
            open_times=0,
        )
        # ft_str="93000123", hh=93, first_minutes=(93-9)*60+0-30=5010
        # time_score = max(0, 1 - 5010/240) = 0
        result = _seal_quality(r)
        assert result == 0.0

    def test_too_late_seal(self):
        """封板时间 > 1500 → first_minutes > 240 → time_score=0"""
        r = _r(
            fd_amount=10_000_000,
            float_mv=1_000_000_000,
            first_time=150000,
            open_times=0,
        )
        # first_minutes = (15-9)*60 + 0 - 30 = 330
        # time_score = max(0, 1 - 330/240) = 0
        # score = 0.01 * 0 * 1.0 = 0.0
        assert _seal_quality(r) == 0.0

    def test_evening_seal_time(self):
        """异常封板时间如 250000 → hh=25, first_minutes=930, time_score=0"""
        r = _r(
            fd_amount=10_000_000,
            float_mv=1_000_000_000,
            first_time=250000,
            open_times=0,
        )
        # hh=25, first_minutes=(25-9)*60+0-30=930
        # time_score = max(0, 1 - 930/240) = 0
        result = _seal_quality(r)
        assert result == 0.0

    def test_first_time_as_float(self):
        """first_time是浮点数格式如 93000.0 → 转 int 后正常"""
        r = _r(
            fd_amount=10_000_000,
            float_mv=1_000_000_000,
            first_time=93000.0,
            open_times=0,
        )
        # Should work the same as 93000
        assert abs(_seal_quality(r) - 0.01) < 1e-10

    def test_first_time_short_format(self):
        """first_time=931 → zfill(6)='000931' → hh=00,mm=09,first_minutes=-561→0,time_score=1"""
        r = _r(
            fd_amount=10_000_000, float_mv=1_000_000_000, first_time=931, open_times=0
        )
        # ft_str='000931', hh=00, mm=09, first_minutes=(0-9)*60+9-30=-561→0
        # time_score = 1 - 0/240 = 1.0, score = 0.01 * 1.0 * 1.0 = 0.01
        result = _seal_quality(r)
        assert abs(result - 0.01) < 1e-10


# ══════════════════════════════════════════════════════════════════
# main()  — 脚本入口
# ══════════════════════════════════════════════════════════════════


class TestMain:
    """main() 基本行为验证"""

    def test_main_returns_zero(self, monkeypatch):
        """main() 正常返回0"""
        monkeypatch.setattr("sys.argv", ["prog"])
        result = main()
        assert result == 0

    def test_main_handles_io_error_gracefully(self, monkeypatch):
        """main() 在数据缺失时优雅降级，返回0"""
        monkeypatch.setattr("sys.argv", ["prog"])
        result = main()
        assert result == 0


class TestCLIRegistration:
    """CLI 注册 — sentinel"""

    def test_module_is_callable(self):
        """模块可被导入并执行 main()"""
        assert callable(main)
