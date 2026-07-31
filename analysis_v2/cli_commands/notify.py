"""`analysis-v2 notify` — multi-channel alert CLI.

Wraps analysis_v2.notify with a CLI for ad-hoc sends and a smoke test.
Default channel is `log` (writes to logger / stdout). For `webhook` channel,
provide --url pointing to your Slack / Feishu / DingTalk incoming webhook.

Usage::

    analysis-v2 notify send --channel log --level warning --message "hello"
    analysis-v2 notify send --channel webhook --url $SLACK_URL \
                              --webhook-channel slack --level critical \
                              --message "策略触发止损"
    analysis-v2 notify test
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from analysis_v2.core.console import err as err_out
from analysis_v2.core.console import out
from analysis_v2.notify import (
    AlertLevel,
    LogNotifier,
    Notifier,
    Router,
    WebhookNotifier,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import argparse


def _build_notifier(channel: str, url: str | None, webhook_channel: str) -> Notifier:
    """根据 CLI 参数构造单个 Notifier。"""
    if channel == "log":
        return LogNotifier()
    if channel == "webhook":
        if not url:
            msg = "--url is required for --channel webhook"
            raise ValueError(msg)
        return WebhookNotifier(url=url, channel=webhook_channel)
    msg = f"unknown channel {channel!r}"
    raise ValueError(msg)


def _cmd_send(args: argparse.Namespace) -> int:
    """发送一条告警到指定通道。"""
    try:
        notifier = _build_notifier(args.channel, args.url, args.webhook_channel)
    except ValueError as exc:
        err_out(f"Error: {exc}")
        return 1

    level = AlertLevel(args.level)
    router = Router([notifier])
    results = router.send(args.message, level=level)

    if args.json:
        out(
            json.dumps(
                {
                    "message": args.message,
                    "level": level.value,
                    "channel": args.channel,
                    "webhook_channel": (
                        args.webhook_channel if args.channel == "webhook" else None
                    ),
                    "results": results,
                },
                ensure_ascii=False,
            )
        )
        return 0

    out(f"[notify {level.value}] -> {args.channel}: {args.message}")
    for name, ok in results.items():
        marker = "OK" if ok else "FAIL"
        out(f"  {name}: {marker}")
    return 0 if all(results.values()) else 2


def _cmd_test(args: argparse.Namespace) -> int:
    """Smoke test: 走 log 通道发一条固定消息。"""
    router = Router([LogNotifier()])
    results = router.send(
        "notify test message",
        level=AlertLevel.INFO,
        source="cli-notify-test",
    )
    if args.json:
        out(
            json.dumps(
                {"test": True, "channel": "log", "results": results},
                ensure_ascii=False,
            )
        )
        return 0
    out("# notify smoke test (log channel)")
    for name, ok in results.items():
        marker = "OK" if ok else "FAIL"
        out(f"  {name}: {marker}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    """注册 `notify ...` 子命令。"""
    p = subparsers.add_parser(
        "notify",
        help=("告警通道：log 兜底 + slack / feishu / dingtalk webhook"),
    )
    sub = p.add_subparsers(dest="notify_action", required=True)

    # send ────────────────────────────────────────────────────────
    ps = sub.add_parser("send", help="发送一条告警到指定通道")
    ps.add_argument(
        "--channel",
        choices=["log", "webhook"],
        required=True,
        help="目标通道（log 写入 logger；webhook 走 IM 接口）",
    )
    ps.add_argument(
        "--level",
        choices=[lv.value for lv in AlertLevel],
        default="info",
        help="告警级别（默认 info）",
    )
    ps.add_argument("--message", type=str, required=True, help="告警正文")
    ps.add_argument(
        "--url",
        type=str,
        default=None,
        help="webhook URL（仅 --channel webhook 时必填）",
    )
    ps.add_argument(
        "--webhook-channel",
        choices=["slack", "feishu", "dingtalk", "raw"],
        default="slack",
        help="webhook 消息格式（默认 slack）",
    )
    ps.add_argument("--json", action="store_true", help="以 JSON 输出")
    ps.set_defaults(handler=_cmd_send)

    # test ────────────────────────────────────────────────────────
    pt = sub.add_parser("test", help="smoke test：log 通道发一条测试消息")
    pt.add_argument("--json", action="store_true", help="以 JSON 输出")
    pt.set_defaults(handler=_cmd_test)
