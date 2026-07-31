"""Tests for analysis_v2.notify — AlertLevel + LogNotifier + WebhookNotifier + Router."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from analysis_v2.notify import (
    AlertLevel,
    LogNotifier,
    Notifier,
    Router,
    WebhookNotifier,
)


# ── AlertLevel ──────────────────────────────────────────────────────


def test_alert_level_has_three_values() -> None:
    """AlertLevel 枚举必须含 info / warning / critical 三个值。"""
    assert {lv.value for lv in AlertLevel} == {"info", "warning", "critical"}


def test_alert_level_is_str_enum() -> None:
    """AlertLevel 必须可与字符串比较（路由/日志均按字符串传递）。"""
    assert AlertLevel("info") is AlertLevel.INFO
    assert AlertLevel("critical").value == "critical"


# ── Notifier ABC ────────────────────────────────────────────────────


def test_notifier_abc_cannot_be_instantiated() -> None:
    """Notifier 是抽象基类；send 未实现时必须抛 TypeError。"""
    with pytest.raises(TypeError):
        Notifier()  # type: ignore[abstract]


# ── LogNotifier ─────────────────────────────────────────────────────


def test_log_notifier_returns_true() -> None:
    """LogNotifier.send 总是返回 True（只写日志，不会失败）。"""
    ln = LogNotifier(logger_name="test.notify.basic")
    assert ln.send("hello", level=AlertLevel.WARNING) is True


def test_log_notifier_writes_to_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证告警正文 + 级别被 logging 模块记录。"""
    ln = LogNotifier(logger_name="test.notify.writes")
    with caplog.at_level(logging.INFO, logger="test.notify.writes"):
        ok = ln.send(
            "hello world",
            level=AlertLevel.WARNING,
            strategy="topk",
        )
    assert ok is True
    matches = [
        rec
        for rec in caplog.records
        if "hello world" in rec.message and rec.levelno == logging.WARNING
    ]
    assert matches, (
        f"no WARNING log with 'hello world': {[r.message for r in caplog.records]}"
    )


def test_log_notifier_includes_meta_in_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """meta 字段以 k=v 形式附加到日志正文。"""
    ln = LogNotifier(logger_name="test.notify.meta")
    with caplog.at_level(logging.INFO, logger="test.notify.meta"):
        ln.send(
            "trigger",
            level=AlertLevel.CRITICAL,
            drawdown=0.25,
            strategy="abc",
        )
    assert any(
        "drawdown=0.25" in rec.message and "strategy=abc" in rec.message
        for rec in caplog.records
    )


# ── WebhookNotifier ─────────────────────────────────────────────────


def test_webhook_notifier_requires_url() -> None:
    """空 URL 必须抛 ValueError（含说明文）。"""
    with pytest.raises(ValueError, match="webhook url is required"):
        WebhookNotifier(url="")  # type: ignore[arg-type]


@patch("analysis_v2.notify.webhook.requests.post")
def test_webhook_slack_format(mock_post: MagicMock) -> None:
    """Slack 格式: {"text": "[LEVEL] message", ...meta}"""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_post.return_value = mock_resp

    n = WebhookNotifier(url="https://hooks.slack.com/x", channel="slack")
    n.send(
        "策略触发止损",
        level=AlertLevel.CRITICAL,
        drawdown=0.25,
    )

    payload = mock_post.call_args.kwargs["json"]
    assert "策略触发止损" in payload["text"]
    assert "[CRITICAL]" in payload["text"]
    assert payload.get("drawdown") == 0.25


@patch("analysis_v2.notify.webhook.requests.post")
def test_webhook_feishu_format(mock_post: MagicMock) -> None:
    """Feishu 格式: {msg_type: interactive, card: {header, elements}}"""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_post.return_value = mock_resp

    n = WebhookNotifier(url="https://open.feishu.cn/x", channel="feishu")
    n.send("hello", level=AlertLevel.WARNING)

    payload = mock_post.call_args.kwargs["json"]
    assert payload["msg_type"] == "interactive"
    assert "header" in payload["card"]
    elements = payload["card"]["elements"]
    assert elements[0]["content"] == "hello"


@patch("analysis_v2.notify.webhook.requests.post")
def test_webhook_dingtalk_format(mock_post: MagicMock) -> None:
    """DingTalk 格式: {msgtype: markdown, markdown: {title, text}}"""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_post.return_value = mock_resp

    n = WebhookNotifier(url="https://oapi.dingtalk.com/x", channel="dingtalk")
    n.send("hello", level=AlertLevel.INFO)

    payload = mock_post.call_args.kwargs["json"]
    assert payload["msgtype"] == "markdown"
    assert payload["markdown"]["text"] == "hello"
    assert "[INFO]" in payload["markdown"]["title"]


@patch("analysis_v2.notify.webhook.requests.post")
def test_webhook_raw_format(mock_post: MagicMock) -> None:
    """raw 格式: 直传 {message, level, ...meta}。"""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_post.return_value = mock_resp

    n = WebhookNotifier(url="https://example.com/x", channel="raw")
    n.send(
        "raw test",
        level=AlertLevel.INFO,
        custom_key="value",
    )

    payload = mock_post.call_args.kwargs["json"]
    assert payload["message"] == "raw test"
    assert payload["level"] == "info"
    assert payload["custom_key"] == "value"


@patch("analysis_v2.notify.webhook.requests.post")
def test_webhook_uses_timeout(mock_post: MagicMock) -> None:
    """webhook 调用必须传 timeout（避免永不返回）。"""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_post.return_value = mock_resp

    n = WebhookNotifier(url="https://x.example/y", channel="slack", timeout=5.0)
    n.send("hi", level=AlertLevel.INFO)
    assert mock_post.call_args.kwargs["timeout"] == 5.0


# ── Router ──────────────────────────────────────────────────────────


def test_router_empty_returns_empty_dict() -> None:
    """无 notifier 时 Router.send 返回空字典。"""
    assert Router().send("hello") == {}


def test_router_add_appends_notifier() -> None:
    """Router.add 把新 notifier 追加到列表。"""
    r = Router()
    r.add(LogNotifier(logger_name="a"))
    r.add(LogNotifier(logger_name="b"))
    assert len(r) == 2


def test_router_returns_per_notifier_results(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Router 返回 dict[notifier_name, bool]。"""
    log_n = LogNotifier(logger_name="test.router.basic")
    r = Router([log_n])

    with caplog.at_level(logging.INFO, logger="test.router.basic"):
        results = r.send("hi", level=AlertLevel.INFO)

    assert results == {"log": True}


@patch("analysis_v2.notify.webhook.requests.post")
def test_router_isolates_channel_failures(
    mock_post: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """单个通道失败不应阻断其它通道。"""
    mock_post.side_effect = RuntimeError("network down")

    log_n = LogNotifier(logger_name="test.router.iso")
    bad_webhook = WebhookNotifier(url="https://hooks.slack.com/x", channel="slack")
    r = Router([log_n, bad_webhook])

    with caplog.at_level(logging.INFO, logger="test.router.iso"):
        results = r.send("test", level=AlertLevel.WARNING)

    assert results["log"] is True
    assert results["webhook"] is False
    assert any("notifier webhook failed" in rec.message for rec in caplog.records)


def test_router_length() -> None:
    """Router 支持 len() 检查已注册通道数。"""
    r = Router(
        [
            LogNotifier(logger_name="a"),
            LogNotifier(logger_name="b"),
        ]
    )
    assert len(r) == 2
