import pytest

from fxmm.microstructure import LimitOrderBook, run_simple_market_making_simulation, seed_background_liquidity


def test_seed_background_liquidity_adds_bids_and_asks() -> None:
    book = LimitOrderBook()

    seed_background_liquidity(book, fair_value=100.0, levels=2, level_spacing=0.5, quantity=10.0)

    assert len(book.bids) == 2
    assert len(book.asks) == 2
    assert book.best_bid().price == pytest.approx(99.5)
    assert book.best_ask().price == pytest.approx(100.5)


def test_simple_market_making_simulation_produces_steps_and_live_pnl() -> None:
    run = run_simple_market_making_simulation(
        steps=5,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.0,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=1,
    )

    assert len(run.steps) == 5
    assert run.final_pnl == pytest.approx(run.steps[-1].book_result.pnl.mark_to_market_pnl)
    assert run.steps[-1].depth_snapshot.best_bid is not None
    assert run.steps[-1].depth_snapshot.best_ask is not None


def test_simple_market_making_simulation_is_reproducible_with_seed() -> None:
    kwargs = {
        "steps": 5,
        "fair_value": 100.0,
        "base_half_spread": 0.25,
        "volatility": 0.0,
        "volatility_spread_multiplier": 0.0,
        "inventory_skew": 0.05,
        "quote_quantity": 5.0,
        "flow_quantity": 10.0,
        "seed": 42,
    }

    first = run_simple_market_making_simulation(**kwargs)
    second = run_simple_market_making_simulation(**kwargs)

    assert [step.market_order_side for step in first.steps] == [step.market_order_side for step in second.steps]
    assert first.final_state == second.final_state
    assert first.final_pnl == pytest.approx(second.final_pnl)


def test_simple_market_making_simulation_rejects_bad_steps() -> None:
    with pytest.raises(ValueError, match="steps"):
        run_simple_market_making_simulation(
            steps=0,
            fair_value=100.0,
            base_half_spread=0.25,
            volatility=0.0,
            volatility_spread_multiplier=0.0,
            inventory_skew=0.05,
            quote_quantity=5.0,
            flow_quantity=10.0,
        )

