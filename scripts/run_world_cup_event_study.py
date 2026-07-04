from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.events import build_event_study, load_event_file, load_fx_feature_files


FEATURE_PATHS = {
    "DEXMXUS": PROJECT_ROOT / "data" / "processed" / "fx" / "DEXMXUS_features.csv",
    "DEXCAUS": PROJECT_ROOT / "data" / "processed" / "fx" / "DEXCAUS_features.csv",
}
EVENT_PATH = PROJECT_ROOT / "data" / "raw" / "events" / "world_cup_2026_events.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "events" / "world_cup_2026_fx_event_study.csv"


def format_optional(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def main() -> None:
    events = load_event_file(EVENT_PATH)
    features = load_fx_feature_files(FEATURE_PATHS)
    result = build_event_study(features, events, pre_window=5, post_window=5)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("World Cup 2026 FX Event Study")
    print(f"events={len(result)}")
    print(f"output={OUTPUT_PATH}")
    print(
        "event_id                   | instrument | requested  | trading    | event_ret | "
        "abs_z | vol_z | post_pre_abs | unusual_ret | unusual_vol"
    )
    print("-" * 126)
    for row in result.itertuples(index=False):
        print(
            f"{row.event_id:<26} | "
            f"{row.instrument:<10} | "
            f"{row.requested_event_date.date()} | "
            f"{row.event_date.date()} | "
            f"{format_optional(row.event_log_return):>9} | "
            f"{format_optional(row.event_abs_return_zscore):>5} | "
            f"{format_optional(row.event_vol_5d_zscore):>5} | "
            f"{format_optional(row.post_vs_pre_abs_return_change):>12} | "
            f"{str(row.is_event_abs_return_unusual):>11} | "
            f"{str(row.is_event_vol_unusual):>11}"
        )


if __name__ == "__main__":
    main()
