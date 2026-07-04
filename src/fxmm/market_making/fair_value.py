from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite


@dataclass(frozen=True)
class FairValueSnapshot:
    fair_value: float
    market_bid: float
    market_ask: float
    as_of: datetime


@dataclass(frozen=True)
class FairValueGuardrails:
    max_mid_deviation_pct: float = 0.02
    max_market_spread_pct: float = 0.05
    max_staleness_seconds: float = 5.0


@dataclass(frozen=True)
class FairValueCheck:
    is_quotable: bool
    market_mid: float
    market_spread: float
    market_spread_pct: float
    mid_deviation_pct: float
    staleness_seconds: float
    issues: tuple[str, ...]


def _require_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _seconds_between(now: datetime, then: datetime) -> float:
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return (now - then).total_seconds()


def check_fair_value_snapshot(
    snapshot: FairValueSnapshot,
    guardrails: FairValueGuardrails,
    now: datetime | None = None,
) -> FairValueCheck:
    """Check whether a fair value is safe enough to quote around."""
    numeric_fields = {
        "fair_value": snapshot.fair_value,
        "market_bid": snapshot.market_bid,
        "market_ask": snapshot.market_ask,
        "max_mid_deviation_pct": guardrails.max_mid_deviation_pct,
        "max_market_spread_pct": guardrails.max_market_spread_pct,
        "max_staleness_seconds": guardrails.max_staleness_seconds,
    }
    for name, value in numeric_fields.items():
        _require_finite(name, value)

    if snapshot.fair_value <= 0:
        raise ValueError("fair_value must be positive")
    if snapshot.market_bid <= 0:
        raise ValueError("market_bid must be positive")
    if snapshot.market_ask <= 0:
        raise ValueError("market_ask must be positive")
    if snapshot.market_bid > snapshot.market_ask:
        raise ValueError("market_bid cannot be greater than market_ask")
    if guardrails.max_mid_deviation_pct <= 0:
        raise ValueError("max_mid_deviation_pct must be positive")
    if guardrails.max_market_spread_pct <= 0:
        raise ValueError("max_market_spread_pct must be positive")
    if guardrails.max_staleness_seconds <= 0:
        raise ValueError("max_staleness_seconds must be positive")

    check_time = now or datetime.now(timezone.utc)
    market_mid = (snapshot.market_bid + snapshot.market_ask) / 2.0
    market_spread = snapshot.market_ask - snapshot.market_bid
    market_spread_pct = market_spread / market_mid
    mid_deviation_pct = abs(snapshot.fair_value - market_mid) / market_mid
    staleness_seconds = _seconds_between(check_time, snapshot.as_of)

    issues: list[str] = []
    if mid_deviation_pct > guardrails.max_mid_deviation_pct:
        issues.append("fair_value_far_from_market_mid")
    if market_spread_pct > guardrails.max_market_spread_pct:
        issues.append("market_spread_too_wide")
    if staleness_seconds > guardrails.max_staleness_seconds:
        issues.append("market_data_stale")
    if staleness_seconds < 0:
        issues.append("market_data_timestamp_in_future")

    return FairValueCheck(
        is_quotable=not issues,
        market_mid=market_mid,
        market_spread=market_spread,
        market_spread_pct=market_spread_pct,
        mid_deviation_pct=mid_deviation_pct,
        staleness_seconds=staleness_seconds,
        issues=tuple(issues),
    )

