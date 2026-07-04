import pytest

from fxmm.research import EVENT_SHOCK_REGIME, NORMAL_REGIME, generate_market_path


def test_generate_market_path_is_reproducible() -> None:
    first = generate_market_path(NORMAL_REGIME, steps=5, seed=11)
    second = generate_market_path(NORMAL_REGIME, steps=5, seed=11)

    assert first == second
    assert len(first) == 5
    assert first[0].fair_value == 100.0
    assert first[-1].future_fair_value > 0


def test_generate_market_path_links_fair_values() -> None:
    path = generate_market_path(EVENT_SHOCK_REGIME, steps=6, seed=4)

    for previous, current in zip(path, path[1:]):
        assert current.fair_value == pytest.approx(previous.future_fair_value)


def test_generate_market_path_rejects_bad_steps() -> None:
    with pytest.raises(ValueError, match="steps"):
        generate_market_path(NORMAL_REGIME, steps=0)
