from pathlib import Path

import pandas as pd
import pytest

from fxmm.events import load_event_file, load_fx_feature_files


def test_load_event_file_rejects_placeholder_dates(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    pd.DataFrame(
        {
            "event_id": ["placeholder"],
            "event_date": ["YYYY-MM-DD"],
            "instrument": ["DEXMXUS"],
            "country": ["Mexico"],
            "event_type": ["match"],
            "description": ["placeholder"],
            "source_url": ["https://example.com"],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="placeholder"):
        load_event_file(path)


def test_load_event_file_parses_dates(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    pd.DataFrame(
        {
            "event_id": ["mexico_opening"],
            "event_date": ["2026-06-11"],
            "instrument": ["DEXMXUS"],
            "country": ["Mexico"],
            "event_type": ["opening_match"],
            "description": ["Mexico opening match"],
            "source_url": ["https://example.com"],
        }
    ).to_csv(path, index=False)

    events = load_event_file(path)

    assert events.loc[0, "event_date"] == pd.Timestamp("2026-06-11")


def test_load_fx_feature_files_rejects_empty_mapping() -> None:
    with pytest.raises(ValueError, match="feature_paths"):
        load_fx_feature_files({})
