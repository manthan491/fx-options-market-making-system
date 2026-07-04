from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.research import build_fx_features


RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fred"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "fx"
SERIES_IDS = ("DEXMXUS", "DEXCAUS")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for series_id in SERIES_IDS:
        input_path = RAW_DIR / f"{series_id}.csv"
        output_path = PROCESSED_DIR / f"{series_id}_features.csv"

        frame = pd.read_csv(input_path)
        features = build_fx_features(frame)
        features.to_csv(output_path, index=False)
        print(f"saved {series_id}: {output_path} ({len(features)} rows)")


if __name__ == "__main__":
    main()

