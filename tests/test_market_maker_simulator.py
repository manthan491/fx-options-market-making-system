from datetime import datetime, timedelta, timezone

import pytest

from fxmm.market_making import (
    FairValueGuardrails,
    FairValueSnapshot,
    Fill,
    InventoryState,
    MarketMakerStepInputs,
    run_market_maker_step,
)


def clean_snapshot(now: datetime) -> FairValueSnapshot:
    return FairValueSnapshot(
        fair_value=100.0,
        market_bid=99.8,
        market_ask=100.2,
        as_of=now,
    )


def base_step_inputs(now: datetime, fills: tuple[Fill, ...] = ()) -> MarketMakerStepInputs:
    return MarketMakerStepInputs(
        state=InventoryState(),
        fair_value_snapshot=clean_snapshot(now),
        guardrails=FairValueGuardrails(),
        base_half_spread=1.0,
        volatility=0.10,
        volatility_spread_multiplier=5.0,
        inventory_skew=0.2,
        fills=fills,
        now=now,
    )


def test_market_maker_step_quotes_when_fair_value_is_clean() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)

    result = run_market_maker_step(base_step_inputs(now))

    assert result.fair_value_check.is_quotable
    assert result.quote is not None
    assert result.quote.bid == pytest.approx(98.5)
    assert result.quote.ask == pytest.approx(101.5)
    assert result.state.position == pytest.approx(0.0)
    assert result.pnl.mark_to_market_pnl == pytest.approx(0.0)


def test_market_maker_step_applies_fills_and_marks_pnl() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)
    fills = (Fill(side="buy", price=98.5, quantity=10.0),)

    result = run_market_maker_step(base_step_inputs(now, fills=fills))

    assert result.state.position == pytest.approx(10.0)
    assert result.state.cash == pytest.approx(-985.0)
    assert result.pnl.mark_to_market_pnl == pytest.approx(15.0)


def test_market_maker_step_does_not_quote_when_data_is_stale() -> None:
    now = datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc)
    snapshot = FairValueSnapshot(
        fair_value=100.0,
        market_bid=99.8,
        market_ask=100.2,
        as_of=now - timedelta(seconds=10),
    )
    inputs = MarketMakerStepInputs(
        state=InventoryState(),
        fair_value_snapshot=snapshot,
        guardrails=FairValueGuardrails(max_staleness_seconds=5),
        base_half_spread=1.0,
        volatility=0.10,
        volatility_spread_multiplier=5.0,
        inventory_skew=0.2,
        now=now,
    )

    result = run_market_maker_step(inputs)

    assert not result.fair_value_check.is_quotable
    assert result.quote is None
    assert "market_data_stale" in result.fair_value_check.issues

