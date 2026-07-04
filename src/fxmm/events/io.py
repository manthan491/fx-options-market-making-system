from pathlib import Path

import pandas as pd


REQUIRED_EVENT_COLUMNS = {
    "event_id",
    "event_date",
    "instrument",
    "country",
    "event_type",
    "description",
    "source_url",
}


def load_event_file(path: str | Path) -> pd.DataFrame:
    events = pd.read_csv(path)
    missing = REQUIRED_EVENT_COLUMNS.difference(events.columns)
    if missing:
        raise ValueError(f"event file missing columns: {sorted(missing)}")
    if events.empty:
        raise ValueError("event file must not be empty")
    if events["event_date"].astype(str).str.contains("YYYY-MM-DD", regex=False).any():
        raise ValueError("event file still contains placeholder YYYY-MM-DD rows")
    events["event_date"] = pd.to_datetime(events["event_date"], errors="raise")
    return events


def load_fx_feature_files(feature_paths: dict[str, str | Path]) -> dict[str, pd.DataFrame]:
    if not feature_paths:
        raise ValueError("feature_paths must not be empty")
    return {instrument: pd.read_csv(path) for instrument, path in feature_paths.items()}
