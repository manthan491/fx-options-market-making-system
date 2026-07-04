from fxmm.ml import build_fill_dataset, generate_simulated_fill_records


def test_generate_simulated_fill_records_creates_labeled_dataset() -> None:
    records = generate_simulated_fill_records(100, seed=5)
    dataset = build_fill_dataset(records)

    assert len(records) == 100
    assert len(dataset) == 100
    assert set(dataset["is_toxic"].unique()) == {0, 1}


def test_generate_simulated_fill_records_is_reproducible() -> None:
    first = generate_simulated_fill_records(10, seed=5)
    second = generate_simulated_fill_records(10, seed=5)

    assert first == second


def test_generate_simulated_fill_records_rejects_bad_noise_parameters() -> None:
    import pytest

    with pytest.raises(ValueError, match="toxic_rate"):
        generate_simulated_fill_records(10, toxic_rate=1.5)

    with pytest.raises(ValueError, match="ambiguity_rate"):
        generate_simulated_fill_records(10, ambiguity_rate=-0.1)

    with pytest.raises(ValueError, match="feature_noise"):
        generate_simulated_fill_records(10, feature_noise=-0.1)
