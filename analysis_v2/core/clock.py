"""统一时区感知时间函数 —— A 股 Asia/Shanghai 时区。

提供:
- now_cn()  : 返回带时区的当前 datetime (Asia/Shanghai)
- today_cn() : 返回当前 date（Asia/Shanghai 日历日）

使用方式:
    from analysis_v2.core.clock import now_cn, today_cn

禁止直接使用 datetime.now() 或 datetime.utcnow()（已被弃用），
跨时区机器上会出错。pre-commit 已配置相关规则。
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

_TZ_CN = ZoneInfo("Asia/Shanghai")


def now_cn() -> datetime:
    """返回带 Asia/Shanghai 时区的当前 datetime。"""
    return datetime.now(_TZ_CN)


def today_cn() -> date:
    """返回 Asia/Shanghai 时区的当前日期。"""
    return datetime.now(_TZ_CN).date()


def now_cn_iso() -> str:
    """返回 Asia/Shanghai 时区的当前时间 ISO 格式字符串。"""
    return datetime.now(_TZ_CN).isoformat()


__all__ = ["now_cn", "today_cn", "now_cn_iso"]