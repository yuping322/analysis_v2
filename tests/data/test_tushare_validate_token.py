"""TushareSource.validate_token() 的启动期探针——不联网，mock `_ensure_pro`。

覆盖：token 非空但已失效/无权限时，SDK 常见行为是静默返回空 DataFrame
而不抛异常（实测确认），validate_token 需要把这种情况转成显式异常，
而不是让调用方误以为 token 可用、去跑一堆表最后全部"写入行数: 0"。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.sources.tushare import TushareSource


def test_validate_token_raises_when_probe_returns_empty(monkeypatch) -> None:
    source = TushareSource(token="fake-token")  # noqa: S106

    class _FakePro:
        def trade_cal(self, **kwargs):
            return pd.DataFrame()

    monkeypatch.setattr(source, "_ensure_pro", _FakePro)

    with pytest.raises(RuntimeError, match="token 可能已失效或权限不足"):
        source.validate_token()


def test_validate_token_passes_when_probe_returns_rows(monkeypatch) -> None:
    source = TushareSource(token="fake-token")  # noqa: S106

    class _FakePro:
        def trade_cal(self, **kwargs):
            return pd.DataFrame({"cal_date": ["20240102"], "is_open": [1]})

    monkeypatch.setattr(source, "_ensure_pro", _FakePro)

    source.validate_token()  # 不抛异常


def test_validate_token_propagates_empty_token_error(monkeypatch) -> None:
    # __init__ 的 `token or os.environ.get(...)` 会在传空字符串时退化读环境变量，
    # 必须先清掉，否则本地/CI 环境里配置了真实 token 会让这个用例失去意义。
    monkeypatch.delenv("ANALYSIS_TUSHARE_TOKEN", raising=False)
    source = TushareSource(token="")

    with pytest.raises(RuntimeError, match="ANALYSIS_TUSHARE_TOKEN 未设置"):
        source.validate_token()
