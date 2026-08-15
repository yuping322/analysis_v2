"""retry.py 错误分类：真限频应重试，环境/配额错误应立即放弃。"""

from __future__ import annotations

from analysis_v2.data_download.retry import is_environment_error, is_retryable


def test_tushare_per_minute_rate_limit_is_retryable() -> None:
    e = Exception("抱歉，您每分钟最多访问该接口500次，请降低访问频率")
    assert is_retryable(e)
    assert not is_environment_error(e)


def test_tushare_ip_quota_exceeded_is_not_retryable() -> None:
    e = Exception("您的IP数量超限，最大数量为5个！")
    assert is_environment_error(e)
    assert not is_retryable(e)


def test_tushare_no_permission_is_not_retryable() -> None:
    e = Exception("没有接口访问权限")
    assert is_environment_error(e)
    assert not is_retryable(e)


def test_tushare_daily_quota_exceeded_is_not_retryable() -> None:
    e = Exception("每日调取次数超过限制")
    assert is_environment_error(e)
    assert not is_retryable(e)


def test_network_errors_still_retryable() -> None:
    assert is_retryable(ConnectionError("boom"))
    assert is_retryable(TimeoutError("boom"))
    assert is_retryable(Exception("connection reset"))


def test_parsing_errors_not_retryable() -> None:
    e = ValueError("invalid literal for int()")
    assert not is_retryable(e)
    assert not is_environment_error(e)


def test_tushare_bad_token_is_environment_error() -> None:
    """实测：token 失效、以及出口 IP 漂移到未授权地址，都返回这条措辞。
    两者都不是重试能解决的，必须走 environment 分支给出可操作提示。"""
    e = Exception("您的token不对，请确认。")
    assert is_environment_error(e)
    assert not is_retryable(e)
