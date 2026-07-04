import pytest

from fxmm.ml import ToxicityPolicy, quote_decision_from_toxic_probability


def test_normal_quote_when_toxic_probability_low() -> None:
    decision = quote_decision_from_toxic_probability(0.10)

    assert decision.should_quote
    assert decision.spread_multiplier == pytest.approx(1.0)
    assert decision.size_multiplier == pytest.approx(1.0)
    assert decision.reason == "normal_quote"


def test_widens_quote_when_toxic_probability_elevated() -> None:
    decision = quote_decision_from_toxic_probability(
        0.50,
        ToxicityPolicy(widen_threshold=0.30, reduce_size_threshold=0.60, stop_quoting_threshold=0.90),
    )

    assert decision.should_quote
    assert decision.spread_multiplier > 1.0
    assert decision.size_multiplier == pytest.approx(1.0)
    assert decision.reason == "widen_quote_toxic_probability_elevated"


def test_reduces_size_when_toxic_probability_high() -> None:
    decision = quote_decision_from_toxic_probability(
        0.70,
        ToxicityPolicy(widen_threshold=0.30, reduce_size_threshold=0.60, stop_quoting_threshold=0.90),
    )

    assert decision.should_quote
    assert decision.spread_multiplier > 1.0
    assert 0.0 < decision.size_multiplier < 1.0
    assert decision.reason == "widen_and_reduce_size_toxic_probability_high"


def test_stops_quoting_when_toxic_probability_too_high() -> None:
    decision = quote_decision_from_toxic_probability(0.85)

    assert not decision.should_quote
    assert decision.size_multiplier == pytest.approx(0.0)
    assert decision.reason == "stop_quoting_toxic_probability_high"


def test_rejects_bad_threshold_order() -> None:
    with pytest.raises(ValueError, match="thresholds"):
        quote_decision_from_toxic_probability(
            0.50,
            ToxicityPolicy(widen_threshold=0.70, reduce_size_threshold=0.60, stop_quoting_threshold=0.90),
        )

