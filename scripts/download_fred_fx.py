from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.data import DEXCAUS, DEXMXUS, download_fred_series

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "fred"


def main() -> None:
    for series in (DEXMXUS, DEXCAUS):
        output_path = download_fred_series(series, OUTPUT_DIR)
        print(f"saved {series.series_id}: {output_path}")


if __name__ == "__main__":
    main()
