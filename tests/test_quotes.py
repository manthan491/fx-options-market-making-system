import pytest

from fxmm.market_making import QuoteInputs, make_inventory_volatility_quote


def test_quote_without_inventory_or_volatility_adjustment() -> None:
    quote = make_inventory_volatility_quote(
        QuoteInputs(
            fair_value=100.0,
            base_half_spread=1.0,
            volatility=0.0,
            volatility_spread_multiplier=0.0,
            inventory=0.0,
            inventory_skew=0.2,
        )
    )

    assert quote.bid == pytest.approx(99.0)
    assert quote.ask == pytest.approx(101.0)
    assert quote.mid == pytest.approx(100.0)
    assert quote.half_spread == pytest.approx(1.0)


def test_volatility_widens_quotes() -> None:
    quote = make_inventory_volatility_quote(
        QuoteInputs(
            fair_value=100.0,
            base_half_spread=1.0,
            volatility=0.20,
            volatility_spread_multiplier=5.0,
            inventory=0.0,
            inventory_skew=0.2,
        )
    )

    assert quote.half_spread == pytest.approx(2.0)
    assert quote.bid == pytest.approx(98.0)
    assert quote.ask == pytest.approx(102.0)


def test_long_inventory_shifts_quote_down() -> None:
    quote = make_inventory_volatility_quote(
        QuoteInputs(
            fair_value=100.0,
            base_half_spread=1.0,
            volatility=0.0,
            volatility_spread_multiplier=0.0,
            inventory=5.0,
            inventory_skew=0.2,
        )
    )

    assert quote.inventory_adjustment == pytest.approx(1.0)
    assert quote.bid == pytest.approx(98.0)
    assert quote.ask == pytest.approx(100.0)


def test_short_inventory_shifts_quote_up() -> None:
    quote = make_inventory_volatility_quote(
        QuoteInputs(
            fair_value=100.0,
            base_half_spread=1.0,
            volatility=0.0,
            volatility_spread_multiplier=0.0,
            inventory=-5.0,
            inventory_skew=0.2,
        )
    )

    assert quote.inventory_adjustment == pytest.approx(-1.0)
    assert quote.bid == pytest.approx(100.0)
    assert quote.ask == pytest.approx(102.0)


def test_rejects_non_positive_bid() -> None:
    with pytest.raises(ValueError, match="non-positive bid"):
        make_inventory_volatility_quote(
            QuoteInputs(
                fair_value=1.0,
                base_half_spread=1.0,
                volatility=0.0,
                volatility_spread_multiplier=0.0,
                inventory=10.0,
                inventory_skew=0.2,
            )
        )

