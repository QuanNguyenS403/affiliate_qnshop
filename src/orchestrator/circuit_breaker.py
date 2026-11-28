"""Circuit Breaker for emergency halting on Meta API policy errors or reach drops > 60%."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any

from src.integrations.notifier import Notifier

logger = logging.getLogger(__name__)


class CircuitBreaker:
    """Monitors Meta API error codes (403/190/368) and reach drops (>60%) to protect Facebook Pages."""

    def __init__(
        self,
        guardrails_config: dict[str, Any],
        notifier: Notifier | None = None,
    ):
        cb_cfg = guardrails_config.get("circuit_breaker", {})
        self.critical_codes: set[int] = {
            int(c) for c in cb_cfg.get("critical_meta_error_codes", [403, 190, 368])
        }
        self.max_reach_drop_ratio: float = float(cb_cfg.get("max_reach_drop_ratio", 0.60))
        self.max_consecutive_failures: int = int(
            cb_cfg.get("max_consecutive_api_failures", 3)
        )
        self.notifier = notifier

        self.status: str = "ACTIVE"  # 'ACTIVE' | 'PAUSED'
        self.trip_reason: str | None = None
        self.tripped_at: datetime | None = None
        self.consecutive_failures: int = 0

    @property
    def is_open(self) -> bool:
        return self.status == "PAUSED"

    def trip(self, reason: str, details: dict[str, Any] | None = None) -> None:
        self.status = "PAUSED"
        self.trip_reason = reason
        self.tripped_at = datetime.now(timezone.utc)
        logger.error("CIRCUIT BREAKER TRIPPED (PAUSED): %s | details=%s", reason, details)
        if self.notifier:
            self.notifier.send_circuit_breaker_alert(reason=reason, details=details or {})

    def reset(self) -> None:
        self.status = "ACTIVE"
        self.trip_reason = None
        self.tripped_at = None
        self.consecutive_failures = 0

    def record_success(self) -> None:
        self.consecutive_failures = 0

    def record_meta_error(self, error_code: int | None, message: str = "") -> bool:
        """Checks if an API error code should immediately trip the Circuit Breaker."""
        self.consecutive_failures += 1
        if error_code is not None and int(error_code) in self.critical_codes:
            self.trip(
                reason=f"critical_meta_error_{error_code}",
                details={"error_code": error_code, "message": message},
            )
            return True

        if self.consecutive_failures >= self.max_consecutive_failures:
            self.trip(
                reason="max_consecutive_api_failures_exceeded",
                details={
                    "consecutive_failures": self.consecutive_failures,
                    "last_error_code": error_code,
                    "message": message,
                },
            )
            return True
        return False

    def check_reach_health(self, page_id: str, health: dict[str, float]) -> bool:
        """Trips if the 5-post average reach drops > 60% compared to the 30-day baseline."""
        drop_ratio = float(health.get("drop_ratio", 0.0))
        baseline_avg = float(health.get("baseline_avg", 0.0))
        if baseline_avg > 0 and drop_ratio > self.max_reach_drop_ratio:
            self.trip(
                reason=f"reach_drop_exceeded_threshold_on_{page_id}",
                details={"page_id": page_id, **health},
            )
            return True
        return False
