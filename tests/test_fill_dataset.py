import pytest

from fxmm.market_making import Fill
from fxmm.ml import FillFeatureRecord, build_fill_dataset


def test_build_fill_dataset_creates_features_and_label() -> None:
    records = (
        FillFeatureRecord(
            fill=Fill(side="sell", price=101.0, quantity=10.0),
            fair_value_at_fill=100.0,
            future_fair_value=102.0,
            spread=2.0,
            inventory=0.0,
            volatility=0.10,
            book_imbalance=0.25,
            market_order_side="buy",
        ),
    )

    dataset = build_fill_dataset(records)

    assert list(dataset["fill_side"]) == ["sell"]
    assert dataset.loc[0, "quote_distance_from_fair"] == pytest.approx(1.0)
    assert dataset.loc[0, "recent_order_flow_imbalance"] == pytest.approx(0.0)
    assert dataset.loc[0, "same_side_run_length"] == 0
    assert dataset.loc[0, "recent_fair_value_volatility"] == pytest.approx(0.0)
    assert dataset.loc[0, "queue_ahead"] == pytest.approx(0.0)
    assert dataset.loc[0, "flow_reaching_our_quote"] == pytest.approx(10.0)
    assert dataset.loc[0, "quoted_quantity"] == pytest.approx(10.0)
    assert dataset.loc[0, "market_regime"] == "normal"
    assert dataset.loc[0, "markout_per_unit"] == pytest.approx(-1.0)
    assert dataset.loc[0, "markout_pnl"] == pytest.approx(-10.0)
    assert dataset.loc[0, "is_toxic"] == 1


def test_build_fill_dataset_handles_benign_fill() -> None:
    records = (
        FillFeatureRecord(
            fill=Fill(side="buy", price=99.0, quantity=5.0),
            fair_value_at_fill=100.0,
            future_fair_value=100.5,
            spread=2.0,
            inventory=-5.0,
            volatility=0.10,
            book_imbalance=-0.10,
            market_order_side="sell",
        ),
    )

    dataset = build_fill_dataset(records)

    assert dataset.loc[0, "markout_per_unit"] == pytest.approx(1.5)
    assert dataset.loc[0, "is_toxic"] == 0


def test_build_fill_dataset_rejects_invalid_book_imbalance() -> None:
    records = (
        FillFeatureRecord(
            fill=Fill(side="buy", price=99.0, quantity=5.0),
            fair_value_at_fill=100.0,
            future_fair_value=100.5,
            spread=2.0,
            inventory=0.0,
            volatility=0.10,
            book_imbalance=2.0,
            market_order_side="sell",
        ),
    )

    with pytest.raises(ValueError, match="book_imbalance"):
        build_fill_dataset(records)


def test_build_fill_dataset_rejects_invalid_sequence_features() -> None:
    records = (
        FillFeatureRecord(
            fill=Fill(side="buy", price=99.0, quantity=5.0),
            fair_value_at_fill=100.0,
            future_fair_value=100.5,
            spread=2.0,
            inventory=0.0,
            volatility=0.10,
            book_imbalance=0.0,
            market_order_side="sell",
            recent_order_flow_imbalance=2.0,
        ),
    )

    with pytest.raises(ValueError, match="recent_order_flow_imbalance"):
        build_fill_dataset(records)


def test_build_fill_dataset_rejects_negative_queue_features() -> None:
    records = (
        FillFeatureRecord(
            fill=Fill(side="buy", price=99.0, quantity=5.0),
            fair_value_at_fill=100.0,
            future_fair_value=100.5,
            spread=2.0,
            inventory=0.0,
            volatility=0.10,
            book_imbalance=0.0,
            market_order_side="sell",
            queue_ahead=-1.0,
        ),
    )

    with pytest.raises(ValueError, match="queue_ahead"):
        build_fill_dataset(records)
