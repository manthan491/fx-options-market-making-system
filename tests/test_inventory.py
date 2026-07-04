import pytest

from fxmm.market_making import Fill, InventoryState, apply_fill, mark_to_market


def test_buy_fill_increases_position_and_decreases_cash() -> None:
    state = InventoryState()

    new_state = apply_fill(state, Fill(side="buy", price=99.0, quantity=10.0))

    assert new_state.position == pytest.approx(10.0)
    assert new_state.cash == pytest.approx(-990.0)


def test_sell_fill_decreases_position_and_increases_cash() -> None:
    state = InventoryState()

    new_state = apply_fill(state, Fill(side="sell", price=101.0, quantity=10.0))

    assert new_state.position == pytest.approx(-10.0)
    assert new_state.cash == pytest.approx(1010.0)


def test_round_trip_spread_capture() -> None:
    state = InventoryState()
    state = apply_fill(state, Fill(side="buy", price=99.0, quantity=10.0))
    state = apply_fill(state, Fill(side="sell", price=101.0, quantity=10.0))

    pnl = mark_to_market(state, fair_value=100.0)

    assert pnl.position == pytest.approx(0.0)
    assert pnl.cash == pytest.approx(20.0)
    assert pnl.mark_to_market_pnl == pytest.approx(20.0)


def test_open_inventory_mark_to_market_pnl() -> None:
    state = InventoryState()
    state = apply_fill(state, Fill(side="buy", price=99.0, quantity=10.0))

    pnl = mark_to_market(state, fair_value=100.0)

    assert pnl.position == pytest.approx(10.0)
    assert pnl.cash == pytest.approx(-990.0)
    assert pnl.mark_to_market_pnl == pytest.approx(10.0)


def test_rejects_invalid_fill_side() -> None:
    with pytest.raises(ValueError, match="side"):
        apply_fill(InventoryState(), Fill(side="hold", price=100.0, quantity=1.0))


def test_rejects_negative_quantity() -> None:
    with pytest.raises(ValueError, match="quantity"):
        apply_fill(InventoryState(), Fill(side="buy", price=100.0, quantity=-1.0))

