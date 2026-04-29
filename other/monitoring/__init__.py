"""
Production Monitoring Layer

Monitors factor performance in production with automated
alerting for decay, drift, and other issues.
"""

from .system import (
    FactorMonitor,
    MonitoringAlert,
    AlertSeverity,
    log_alert_handler,
    email_alert_handler,
    slack_alert_handler
)

__all__ = [
    "FactorMonitor",
    "MonitoringAlert",
    "AlertSeverity",
    "log_alert_handler",
    "email_alert_handler",
    "slack_alert_handler",
]