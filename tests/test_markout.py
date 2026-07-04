import pytest

from fxmm.market_making import Fill, markout_fill, markout_fills


def test_buy_fill_positive_markout_when_future_value_rises() -> None:
    result = markout_fill(Fill(side="buy", price=99.0, quantity=10.0), future_fair_value=100.0)

    assert result.markout_per_unit == pytest.approx(1.0)
    assert result.markout_pnl == pytest.approx(10.0)
    assert not result.is_toxic


def test_buy_fill_toxic_when_future_value_falls() -> None:
    result = markout_fill(Fill(side="buy", price=99.0, quantity=10.0), future_fair_value=98.0)

    assert result.markout_per_unit == pytest.approx(-1.0)
    assert result.markout_pnl == pytest.approx(-10.0)
    assert result.is_toxic


def test_sell_fill_positive_markout_when_future_value_falls() -> None:
    result = markout_fill(Fill(side="sell", price=101.0, quantity=10.0), future_fair_value=100.0)

    assert result.markout_per_unit == pytest.approx(1.0)
    assert result.markout_pnl == pytest.approx(10.0)
    assert not result.is_toxic


def test_sell_fill_toxic_when_future_value_rises() -> None:
    result = markout_fill(Fill(side="sell", price=101.0, quantity=10.0), future_fair_value=102.0)

    assert result.markout_per_unit == pytest.approx(-1.0)
    assert result.markout_pnl == pytest.approx(-10.0)
    assert result.is_toxic


def test_toxicity_threshold_ignores_tiny_negative_markout() -> None:
    result = markout_fill(
        Fill(side="sell", price=101.0, quantity=10.0),
        future_fair_value=101.02,
        toxicity_threshold=0.05,
    )

    assert result.markout_per_unit == pytest.approx(-0.02)
    assert not result.is_toxic


def test_markout_fills_handles_multiple_fills() -> None:
    results = markout_fills(
        (
            Fill(side="buy", price=99.0, quantity=5.0),
            Fill(side="sell", price=101.0, quantity=5.0),
        ),
        future_fair_value=100.0,
    )

    assert len(results) == 2
    assert [result.markout_pnl for result in results] == pytest.approx([5.0, 5.0])

