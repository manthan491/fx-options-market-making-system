import pytest

from fxmm.data import fred_csv_url, parse_fred_csv


def test_fred_csv_url() -> None:
    assert fred_csv_url("DEXMXUS") == "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXMXUS"


def test_parse_fred_csv() -> None:
    csv_text = """observation_date,DEXMXUS
2026-06-22,17.3287
2026-06-23,17.5430
2026-06-24,.
"""

    frame = parse_fred_csv(csv_text, "DEXMXUS")

    assert list(frame.columns) == ["date", "value"]
    assert len(frame) == 2
    assert frame["value"].tolist() == pytest.approx([17.3287, 17.5430])


def test_parse_fred_csv_rejects_wrong_series() -> None:
    csv_text = """observation_date,DEXMXUS
2026-06-22,17.3287
"""

    with pytest.raises(ValueError, match="DEXCAUS"):
        parse_fred_csv(csv_text, "DEXCAUS")

