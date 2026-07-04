from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


FRED_DOWNLOAD_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


@dataclass(frozen=True)
class FredSeries:
    series_id: str
    description: str


DEXMXUS = FredSeries("DEXMXUS", "Mexican pesos to one U.S. dollar")
DEXCAUS = FredSeries("DEXCAUS", "Canadian dollars to one U.S. dollar")


def fred_csv_url(series_id: str) -> str:
    """Return the FRED CSV download URL for a series."""
    if not series_id:
        raise ValueError("series_id must not be empty")
    return f"{FRED_DOWNLOAD_URL}?id={series_id}"


def parse_fred_csv(csv_text: str, series_id: str) -> pd.DataFrame:
    """Parse a FRED CSV into date/value columns."""
    if not csv_text.strip():
        raise ValueError("csv_text must not be empty")
    if not series_id:
        raise ValueError("series_id must not be empty")

    frame = pd.read_csv(StringIO(csv_text))
    if "observation_date" not in frame.columns:
        raise ValueError("FRED CSV must contain observation_date")
    if series_id not in frame.columns:
        raise ValueError(f"FRED CSV must contain {series_id}")

    parsed = frame.rename(columns={"observation_date": "date", series_id: "value"})[["date", "value"]].copy()
    parsed["date"] = pd.to_datetime(parsed["date"])
    parsed["value"] = pd.to_numeric(parsed["value"].replace(".", pd.NA), errors="coerce")
    parsed = parsed.dropna(subset=["value"]).sort_values("date").reset_index(drop=True)
    return parsed


def download_fred_series(series: FredSeries, output_dir: Path) -> Path:
    """Download a FRED series CSV and save the parsed dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(fred_csv_url(series.series_id), timeout=30) as response:
        csv_text = response.read().decode("utf-8")

    frame = parse_fred_csv(csv_text, series.series_id)
    output_path = output_dir / f"{series.series_id}.csv"
    frame.to_csv(output_path, index=False)
    return output_path
