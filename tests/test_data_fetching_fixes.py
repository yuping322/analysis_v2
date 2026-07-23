"""测试本轮数据获取问题排查中已实施的修复。

背景：一次全量运行时一致性扫描（tushare/akshare/eastmoney，310 组 method×source
真实调用）发现了四类问题，本文件覆盖对应修复的回归测试：

1. tushare SDK 默认走 http，被本环境代理拦截后静默返回空表 —— 强制 https
2. tushare 20 处适配器方法调用了服务器不识别的接口名（"请指定正确的接口名"）
   —— 逐一核对真实接口后改名
3. akshare 19+ 处方法裸调用无超时保护，且 call_with_timeout 本身不会终止
   底层线程/调用，仅仅是放弃等待 —— 补齐 _network_timeout(socket 级超时)
4. akshare/eastmoney 12 处方法底层用 py_mini_racer(内嵌 V8) 的接口在本环境
   会段错误崩溃整个进程 —— 用 call_akshare_in_subprocess 做子进程隔离

测试原则：验证"调用了正确的接口名/使用了正确的隔离机制"，不依赖真实网络/token
（那类验证已经在开发过程中用真实 API 做过，见对应 commit message）。
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

DATA_DIR = Path(__file__).parent.parent / "analysis_v2" / "data"


# ---------------------------------------------------------------------------
# 共享 helper
# ---------------------------------------------------------------------------


def _make_mock_tushare_adapter():
    """构造一个 _pro 被 mock 掉的 TushareDataSource，不触网。"""
    from analysis_v2.core.date_utils import tushare_date
    from analysis_v2.data.tushare_adapter import TushareDataSource

    adapter = TushareDataSource.__new__(TushareDataSource)
    adapter._pro = MagicMock()
    adapter._normalize_symbol = lambda x: x
    adapter._normalize_date = lambda x: tushare_date(x) if x else None
    return adapter


def _method_source(file_path: Path, method_name: str) -> str:
    """提取某个方法（含首个匹配到的同名定义）的完整源码文本。"""
    tree = ast.parse(file_path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            return ast.get_source_segment(file_path.read_text(), node) or ""
    msg = f"method {method_name} not found in {file_path}"
    raise AssertionError(msg)


# ---------------------------------------------------------------------------
# 1. tushare SDK 强制走 https
# ---------------------------------------------------------------------------


class TestTushareHttpsUrlFix:
    """tushare SDK 硬编码走 http://api.waditu.com，部分网络出口只放行 https，
    会被 403 静默吞成空表（DataApi.query 的 `if res: ... else: return
    pd.DataFrame()`）。_ensure_pro() 必须强制改成 https。"""

    def test_ensure_pro_forces_https(self, monkeypatch):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        fake_ts = MagicMock()
        fake_pro = MagicMock()
        fake_ts.pro_api.return_value = fake_pro

        monkeypatch.setenv("ANALYSIS_TUSHARE_TOKEN", "fake-token")
        adapter = TushareDataSource()
        with patch.dict("sys.modules", {"tushare": fake_ts}):
            adapter._ensure_pro()

        assert fake_pro._DataApi__http_url == "https://api.waditu.com/dataapi"


# ---------------------------------------------------------------------------
# 2. tushare 接口名修正 —— 数据驱动，逐一验证调用了正确的 self._pro.<name>
# ---------------------------------------------------------------------------

# (方法名, 正确接口名, 调用参数, 该接口名在源码中出现的次数下限)
TUSHARE_API_NAME_FIXES = [
    ("get_shareholder_changes", "stk_holdernumber", {"symbol": "000001"}),
    ("get_shareholder_data", "stk_holdernumber", {"symbol": "000001"}),
    ("get_top10_float_shareholders", "top10_floatholders", {"symbol": "000001"}),
    ("get_restricted_release", "share_float", {"symbol": "000001"}),
    ("get_chip_distribution", "cyq_chips", {"symbol": "000001"}),
    ("get_index_minute", "stk_mins", {"symbol": "000300", "freq": "5min"}),
    ("get_cpi_data", "cn_cpi", {}),
    ("get_ppi_data", "cn_ppi", {}),
    ("get_pmi_index", "cn_pmi", {}),
    ("get_gdp", "cn_gdp", {}),
    ("get_bond_yield", "cb_rate", {}),
    ("get_m2_supply", "cn_m", {}),
    ("get_social_financing", "sf_month", {}),
    ("get_gold_price", "sge_daily", {}),
    ("get_currency_exchange_rate", "fx_daily", {}),
    ("get_concept_list", "ths_index", {}),
    ("get_disclosure_date", "disclosure_date", {"symbol": "000001"}),
    ("get_commodity_futures_daily", "fut_daily", {"symbol": "RB主连"}),
    ("get_stock_minute", "stk_mins", {"symbol": "000001", "date": "2026-07-17"}),
]

# 曾经错误使用过、已确认修复的接口名，不应再被任何方法调用
# （concept_detail 本身仍是未解决项，不在此列——见 tushare_adapter.py 里
# get_concept_detail 的注释）
WRONG_API_NAMES = [
    "stk_holdernum",
    "top10_float_holders",
    "shares_chg",
    "stk_chipinfo",
    "index_minut",
    "mindex_bar",
    "china_bond_yield",
    "brokerRecommend",
]


class TestTushareCorrectApiNames:
    """每个曾经调错接口名的方法，现在必须调用验证过的正确接口名。"""

    @pytest.mark.parametrize(
        ("method_name", "correct_api", "kwargs"), TUSHARE_API_NAME_FIXES
    )
    def test_calls_correct_api_name(self, method_name, correct_api, kwargs):
        """核心断言只有一条：被 mock 的 self._pro.<correct_api> 确实被调用了。

        这直接证明方法调用的是验证过的正确接口名，不依赖各方法后续列映射/
        重命名逻辑（那是既有逻辑，不是本轮改动内容，用任意占位列名去跑容易
        因为凑不出它期望的原始列名而产生噪声失败）。
        """
        adapter = _make_mock_tushare_adapter()
        adapter._ensure_pro = lambda: None  # 已有 _pro，正常应直接跳过；显式保险

        # 给一个通用、覆盖常见后处理列名的占位 DataFrame，让"调用是否成功"这一
        # 更强的信号也能在多数方法上通过；调不到 mock 时会得到全新的 MagicMock
        # （其 .empty 访问会抛错或不满足 DataFrame 类型，而不是这里的空表）。
        raw_df = pd.DataFrame(
            {
                "date": ["20260717"],
                "trade_date": ["20260717"],
                "ts_code": ["000001.SZ"],
                "月份": ["2026年06月份"],
            }
        )
        getattr(adapter._pro, correct_api).return_value = raw_df

        method = getattr(adapter, method_name)
        try:
            method(**kwargs)
        except Exception:
            pass  # 后处理逻辑可能因占位列不完整而报错，不是本测试关心的点

        mocked = getattr(adapter._pro, correct_api)
        assert mocked.called, (
            f"{method_name} 应该调用 self._pro.{correct_api}，但没有调用到"
        )

    def test_broker_recommend_uses_correct_name_and_param(self):
        """get_broker_recommend: 接口名从 brokerRecommend(camelCase, 不存在)
        改为 broker_recommend；参数从 report_date= 改为 month=（真实必填参数）。"""
        adapter = _make_mock_tushare_adapter()
        adapter._pro.broker_recommend.return_value = pd.DataFrame({"x": [1]})

        result = adapter.get_broker_recommend(report_date="2026-06-30")

        assert not result.empty
        _, called_kwargs = adapter._pro.broker_recommend.call_args
        assert "month" in called_kwargs, (
            "broker_recommend 的必填参数是 month(YYYYMM)，不是 report_date"
        )
        assert called_kwargs["month"] == "202606"

    @pytest.mark.parametrize("wrong_name", WRONG_API_NAMES)
    def test_wrong_api_name_no_longer_used(self, wrong_name):
        """回归防护：这些确认错误的接口名不应再出现在任何 self._pro.<name>( 调用里。"""
        source = (DATA_DIR / "tushare_adapter.py").read_text()
        assert f"self._pro.{wrong_name}(" not in source, (
            f"tushare_adapter.py 仍在调用已确认错误的接口名 {wrong_name!r}"
        )

    def test_macro_dispatch_methods_use_correct_names(self):
        """get_macro_indicator / get_macro_series 内部按 indicator_type 分派，
        cpi/ppi/pmi/gdp 分支也要用修复后的接口名（m2/shibor/tfinancing/gold/
        crude_oil/currency 除外——这几个改用了 sf_month/sge_daily/fx_daily/
        cn_m，已在下面单独覆盖）。"""
        source = (DATA_DIR / "tushare_adapter.py").read_text()
        for method_name in ("get_macro_indicator", "get_macro_series"):
            body = _method_source(DATA_DIR / "tushare_adapter.py", method_name)
            for correct in ("cn_cpi", "cn_ppi", "cn_pmi", "cn_gdp"):
                assert f"self._pro.{correct}(" in body, (
                    f"{method_name} 里应包含 self._pro.{correct}( 调用"
                )
            for wrong in (
                "self._pro.cpi(",
                "self._pro.ppi(",
                "self._pro.pmi(",
                "self._pro.gdp(",
            ):
                assert wrong not in body, f"{method_name} 仍在用错误接口名: {wrong}"


# ---------------------------------------------------------------------------
# 3. eastmoney 报错信息携带真实原因
# ---------------------------------------------------------------------------


class TestEastmoneyErrorMessage:
    """_require_available() 抛错时必须带上 is_available() 探测失败的真实原因，
    不能只报通用的"未初始化"（会把排查者引向错误方向）。"""

    def test_error_includes_real_reason(self):
        from analysis_v2.core.exceptions import DataSourceUnavailableError
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

        adapter = EastMoneyDataSource.__new__(EastMoneyDataSource)
        adapter._available = True
        adapter._consecutive_failures = 0
        adapter._circuit_open_until = 0.0
        adapter._probe_ok = False
        adapter._probe_last_time = 0.0
        adapter._probe_ttl = 30.0
        adapter._probe_fail_reason = (
            "网络探测失败: HTTP 403 from https://push2.eastmoney.com/x"
        )

        with pytest.raises(DataSourceUnavailableError) as exc_info:
            adapter._require_available()

        msg = str(exc_info.value)
        assert "未初始化" not in msg or "网络探测失败" in msg, (
            "报错信息应包含真实探测失败原因，而不只是笼统的'未初始化'"
        )
        assert "网络探测失败" in msg
        assert "403" in msg


# ---------------------------------------------------------------------------
# 4. akshare: call_with_timeout 必须配合 _network_timeout
# ---------------------------------------------------------------------------


class TestAkshareNetworkTimeoutCoverage:
    """call_with_timeout() 只是放弃等待，不会终止底层被卡住的线程——线程会一直
    占着共享 ThreadPoolExecutor 的槽位，在进程退出阶段与其清理逻辑冲突导致
    整个进程挂起。必须配合 _network_timeout()（socket 级超时，能让底层调用
    真正终止）一起使用。此测试防止未来新增 call_with_timeout 调用点时漏包。
    """

    def test_every_call_with_timeout_site_has_network_timeout(self):
        source = (DATA_DIR / "akshare_adapter.py").read_text()
        lines = source.splitlines()

        unwrapped = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if (
                "call_with_timeout(" in line
                and "def call_with_timeout" not in line
                and stripped != "call_with_timeout,"
            ):
                context = "\n".join(lines[max(0, i - 2) : i])
                if "_network_timeout" not in context:
                    unwrapped.append((i + 1, stripped[:70]))

        assert not unwrapped, (
            "以下 call_with_timeout( 调用点缺少 _network_timeout() 包裹，"
            "底层调用卡住时会导致整个进程在退出阶段挂起:\n"
            + "\n".join(f"  line {ln}: {txt}" for ln, txt in unwrapped)
        )


# ---------------------------------------------------------------------------
# 5. call_akshare_in_subprocess: 子进程隔离机制本身
# ---------------------------------------------------------------------------


class TestCallAkshareInSubprocess:
    """验证子进程隔离 helper 对四种结局的处理：成功、子进程内 Python 异常、
    子进程崩溃(非零退出码)、超时。用 mock 掉 subprocess.run 做确定性验证——
    真实场景下的效果（会段错误的接口不再拖垮调用方）已经在开发过程中用
    真实 akshare 调用验证过，见对应 commit message。"""

    def test_success_returns_unpickled_result(self, tmp_path, monkeypatch):
        import pickle

        from analysis_v2.data import _error

        expected_df = pd.DataFrame({"a": [1, 2, 3]})

        def fake_run(cmd, timeout, capture_output):
            out_path = cmd[-1]
            with Path(out_path).open("wb") as f:
                pickle.dump(expected_df, f)
            return subprocess.CompletedProcess(cmd, returncode=0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        result = _error.call_akshare_in_subprocess("some_func", 10.0, symbol="000001")
        pd.testing.assert_frame_equal(result, expected_df)

    def test_exception_in_subprocess_propagates_to_caller(self, monkeypatch):
        import pickle

        from analysis_v2.data import _error

        def fake_run(cmd, timeout, capture_output):
            out_path = cmd[-1]
            with Path(out_path).open("wb") as f:
                pickle.dump(ValueError("boom from subprocess"), f)
            return subprocess.CompletedProcess(cmd, returncode=0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        with pytest.raises(ValueError, match="boom from subprocess"):
            _error.call_akshare_in_subprocess("some_func", 10.0)

    def test_nonzero_returncode_returns_none_not_raise(self, monkeypatch):
        """子进程以非零退出码结束（如被 SIGSEGV 杀死）时，父进程必须能优雅地
        拿到 None，而不是自己也跟着崩溃或抛出未处理异常。"""
        from analysis_v2.data import _error

        def fake_run(cmd, timeout, capture_output):
            return subprocess.CompletedProcess(cmd, returncode=-11)  # SIGSEGV

        monkeypatch.setattr(subprocess, "run", fake_run)
        result = _error.call_akshare_in_subprocess("some_func", 10.0)
        assert result is None

    def test_timeout_returns_none_not_raise(self, monkeypatch):
        from analysis_v2.data import _error

        def fake_run(cmd, timeout, capture_output):
            raise subprocess.TimeoutExpired(cmd, timeout)

        monkeypatch.setattr(subprocess, "run", fake_run)
        result = _error.call_akshare_in_subprocess("some_func", 10.0)
        assert result is None

    def test_real_subprocess_crash_does_not_kill_caller(self):
        """端到端(非 mock)证明：一个真实子进程即使收到 SIGSEGV 而崩溃，
        父进程（这里就是 pytest 自身）完全不受影响 —— 这是子进程隔离
        相比线程池隔离的核心优势（线程池里的崩溃是 C 级致命错误，
        会直接杀死整个解释器）。"""
        import sys

        script = "import os\nos.kill(os.getpid(), 11)\n"
        proc = subprocess.run(  # noqa: S603 -- 固定字面量脚本，不是外部输入
            [sys.executable, "-c", script], timeout=10, check=False
        )
        assert proc.returncode != 0  # 子进程确实崩了
        # 走到这一行，就已经是这个测试的全部意义：父进程活着


# ---------------------------------------------------------------------------
# 6. _is_py_mini_racer_broken 探测改用子进程做真实调用
# ---------------------------------------------------------------------------


class TestMiniRacerDetectionUsesSubprocess:
    """原探测只构造 MiniRacer() 做 trivial eval，本环境下这一步始终成功，
    测不出真实解密调用会段错误崩溃——探测必须换成经 call_akshare_in_subprocess
    的真实代表性调用。"""

    def test_probe_uses_subprocess_helper(self):
        node = None
        tree = ast.parse((DATA_DIR / "akshare_adapter.py").read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name == "_is_py_mini_racer_broken":
                node = n
                break
        assert node is not None, "_is_py_mini_racer_broken 未找到"

        calls = [ast.dump(c) for c in ast.walk(node) if isinstance(c, ast.Call)]
        assert any("call_akshare_in_subprocess" in c for c in calls), (
            "_is_py_mini_racer_broken 应通过 call_akshare_in_subprocess 做真实探测调用，"
            "而不是仅构造 MiniRacer() 做 trivial eval"
        )
        assert not any("MiniRacer" in c for c in calls), (
            "trivial 的 MiniRacer() 构造检测在本环境测不出真实崩溃，代码里不应再有这个调用"
            "（文档字符串里提及没关系，这里只检查实际的函数调用节点）"
        )


# ---------------------------------------------------------------------------
# 7. 12 处已知会崩溃的方法必须走子进程隔离
# ---------------------------------------------------------------------------

# (adapter 文件名, 方法名, 该方法体内必须出现的 akshare 函数名字符串)
CRASH_PRONE_METHODS = [
    ("akshare_adapter.py", "get_concept_list_ths", "stock_board_concept_info_ths"),
    ("akshare_adapter.py", "get_etf_hist_sina", "fund_etf_hist_sina"),
    ("akshare_adapter.py", "get_index_valuation", "stock_index_pb_lg"),
    ("akshare_adapter.py", "get_industry_classification", "stock_profile_cninfo"),
    ("akshare_adapter.py", "get_industry_daily", "stock_board_industry_index_ths"),
    ("akshare_adapter.py", "get_industry_list", "stock_board_industry_name_ths"),
    ("akshare_adapter.py", "get_stock_info", "stock_profile_cninfo"),
    (
        "akshare_adapter.py",
        "get_technical_ranking",
        None,
    ),  # 动态 func_name，见下方单独测试
    ("eastmoney_adapter.py", "get_stock_minute", "stock_zh_a_minute"),
]


class TestCrashProneMethodsUseSubprocess:
    """这批方法底层用到 py_mini_racer(内嵌 V8) 的 akshare 接口，在本环境会以
    SIGSEGV/SIGILL 崩溃整个 Python 进程（C 级致命错误，无法被 except 捕获）。
    必须经 call_akshare_in_subprocess 调用，绝不能是裸的 ak.<func>(...)。"""

    @pytest.mark.parametrize(
        ("filename", "method_name", "api_name"), CRASH_PRONE_METHODS
    )
    def test_uses_subprocess_not_bare_call(self, filename, method_name, api_name):
        file_path = DATA_DIR / filename
        body = _method_source(file_path, method_name)

        assert "call_akshare_in_subprocess" in body, (
            f"{filename}::{method_name} 底层接口已知会段错误崩溃整个进程，"
            f"必须经 call_akshare_in_subprocess 调用"
        )
        if api_name:
            assert f'"{api_name}"' in body or f"'{api_name}'" in body, (
                f"{filename}::{method_name} 应在 call_akshare_in_subprocess 调用里"
                f"传入函数名 {api_name!r}"
            )
            assert f"ak.{api_name}(" not in body, (
                f"{filename}::{method_name} 不应再有裸调用 ak.{api_name}("
            )

    def test_technical_ranking_dynamic_dispatch_uses_subprocess(self):
        """get_technical_ranking 通过 _TECH_RANKING_MAP 动态解析函数名，
        必须把函数名字符串传给 call_akshare_in_subprocess，而不是先
        getattr(ak, func_name) 再直接调用。"""
        body = _method_source(DATA_DIR / "akshare_adapter.py", "get_technical_ranking")
        assert "call_akshare_in_subprocess(func_name" in body.replace(" ", "") or (
            "call_akshare_in_subprocess(" in body and "func_name" in body
        )

    def test_get_stock_minute_akshare_uses_subprocess(self):
        """akshare 侧 get_stock_minute 通过 _fetch_tx_minute 内部调用
        ak.stock_zh_a_minute，同样必须走子进程隔离。"""
        body = _method_source(DATA_DIR / "akshare_adapter.py", "_fetch_tx_minute")
        assert "call_akshare_in_subprocess" in body
        assert '"stock_zh_a_minute"' in body
        assert "ak.stock_zh_a_minute(" not in body

    def test_dragon_tiger_summary_and_detail_have_total_time_budget_or_timeout(self):
        """get_dragon_tiger_detail 是最多 60 天 × 20 股 × 2 方向的嵌套循环，
        单靠每次调用有超时还不够——必须有总时长预算硬顶，否则最坏情况仍可能
        运行数十分钟。"""
        body = _method_source(
            DATA_DIR / "akshare_adapter.py", "get_dragon_tiger_detail"
        )
        assert "_TOTAL_BUDGET_SECONDS" in body or "time.monotonic()" in body, (
            "get_dragon_tiger_detail 的嵌套循环应有总时长预算，防止最坏情况下无限期运行"
        )


# ---------------------------------------------------------------------------
# 8. adapter_audit.py（本轮新增的静态审计模块）
# ---------------------------------------------------------------------------


class TestAdapterAuditClassification:
    """analysis_v2/evaluation/statistics/data_quality/adapter_audit.py 的
    分类逻辑本身也是本轮新增代码，需要覆盖。"""

    @staticmethod
    def _mod():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "adapter_audit",
            Path(__file__).parent.parent
            / "analysis_v2"
            / "evaluation"
            / "statistics"
            / "data_quality"
            / "adapter_audit.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_classify_real_implementation(self):
        mod = self._mod()
        tree = ast.parse(
            "def get_x(self):\n"
            "    df = self._pro.something()\n"
            "    if df is None or df.empty:\n"
            "        return pd.DataFrame()\n"
            "    return df.rename(columns={'a': 'b'})\n"
        )
        fn = tree.body[0]
        assert mod.classify_method(fn) == "real"

    def test_classify_notimpl_stub(self):
        mod = self._mod()
        tree = ast.parse(
            "def get_x(self):\n    raise NotImplementedError('not supported')\n"
        )
        fn = tree.body[0]
        assert mod.classify_method(fn) == "notimpl"

    def test_classify_empty_stub(self):
        mod = self._mod()
        tree = ast.parse(
            "def get_x(self):\n"
            "    logger.warning('not available')\n"
            "    return pd.DataFrame()\n"
        )
        fn = tree.body[0]
        assert mod.classify_method(fn) == "empty"

    def test_single_source_methods_detects_unique_real(self):
        mod = self._mod()
        matrix = {
            "a": {"m1": "real", "m2": "real"},
            "b": {"m1": "empty", "m2": "real"},
        }
        single = mod.single_source_methods(matrix)
        assert single == {"a": ["m1"]}
