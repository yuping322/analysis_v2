"""Event-API based sentiment pool collector.

This compatibility entry point deliberately avoids importing a vendor data
library.  The configured ``AutoDataSource`` router remains the only network
access path for event tables.
"""

from __future__ import annotations

from datetime import date, timedelta

from analysis_v2.api import fetch_event


def collect_event_pools(
    *, backfill: bool = False, days: int = 14
) -> dict[str, dict[str, int]]:
    """Fetch limit-up/down pools and write them through the event API."""
    dates = [date.today()]
    if backfill:
        dates = [date.today() - timedelta(days=i) for i in range(days)]
    collected: dict[str, dict[str, int]] = {}
    for current in dates:
        date_value = current.isoformat()
        up = fetch_event("limit_up_pool", date=date_value, write_cache=True)
        down = fetch_event("limit_down_pool", date=date_value, write_cache=True)
        if not up.empty or not down.empty:
            collected[date_value] = {"limit_up": len(up), "limit_down": len(down)}
    return collected


__all__ = ["collect_event_pools"]
