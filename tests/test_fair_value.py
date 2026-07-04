from datetime import datetime, timedelta, timezone

import pytest

from fxmm.market_making import FairValueGuardrails, FairValueSnapshot, check_fair_value_snapshot


def test_fair_value_snapshot_is_quotable_when_clean() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)
    snapshot = FairValueSnapshot(
        fair_value=100.10,
        market_bid=99.90,
        market_ask=100.30,
        as_of=now - timedelta(seconds=1),
    )

    check = check_fair_value_snapshot(snapshot, FairValueGuardrails(), now=now)

    assert check.is_quotable
    assert check.market_mid == pytest.approx(100.10)
    assert check.market_spread == pytest.approx(0.40)
    assert check.issues == ()


def test_flags_fair_value_far_from_market_mid() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)
    snapshot = FairValueSnapshot(
        fair_value=110.0,
        market_bid=99.0,
        market_ask=101.0,
        as_of=now,
    )

    check = check_fair_value_snapshot(snapshot, FairValueGuardrails(max_mid_deviation_pct=0.02), now=now)

    assert not check.is_quotable
    assert "fair_value_far_from_market_mid" in check.issues


def test_flags_wide_market_spread() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)
    snapshot = FairValueSnapshot(
        fair_value=100.0,
        market_bid=95.0,
        market_ask=105.0,
        as_of=now,
    )

    check = check_fair_value_snapshot(snapshot, FairValueGuardrails(max_market_spread_pct=0.05), now=now)

    assert not check.is_quotable
    assert "market_spread_too_wide" in check.issues


def test_flags_stale_market_data() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)
    snapshot = FairValueSnapshot(
        fair_value=100.0,
        market_bid=99.9,
        market_ask=100.1,
        as_of=now - timedelta(seconds=10),
    )

    check = check_fair_value_snapshot(snapshot, FairValueGuardrails(max_staleness_seconds=5), now=now)

    assert not check.is_quotable
    assert "market_data_stale" in check.issues


def test_rejects_crossed_market() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)
    snapshot = FairValueSnapshot(
        fair_value=100.0,
        market_bid=101.0,
        market_ask=100.0,
        as_of=now,
    )

    with pytest.raises(ValueError, match="market_bid"):
        check_fair_value_snapshot(snapshot, FairValueGuardrails(), now=now)

