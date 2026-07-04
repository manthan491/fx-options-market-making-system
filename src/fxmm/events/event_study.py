from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EventWindowResult:
    event_id: str
    requested_event_date: pd.Timestamp
    event_date: pd.Timestamp
    instrument: str
    event_log_return: float | None
    event_abs_log_return: float | None
    event_realized_vol_5d: float | None
    pre_window_mean_abs_return: float | None
    post_window_mean_abs_return: float | None
    pre_window_mean_vol_5d: float | None
    post_window_mean_vol_5d: float | None
    post_vs_pre_abs_return_change: float | None
    post_vs_pre_vol_5d_change: float | None
    baseline_mean_abs_return: float | None
    baseline_std_abs_return: float | None
    event_abs_return_zscore: float | None
    baseline_mean_vol_5d: float | None
    baseline_std_vol_5d: float | None
    event_vol_5d_zscore: float | None
    is_event_abs_return_unusual: bool
    is_event_vol_unusual: bool


def _validate_features(frame: pd.DataFrame) -> None:
    required = {"date", "log_return", "realized_vol_5d"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"feature frame missing columns: {sorted(missing)}")


def _validate_events(events: pd.DataFrame) -> None:
    required = {"event_id", "event_date", "instrument"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"events frame missing columns: {sorted(missing)}")


def _mean_or_none(series: pd.Series) -> float | None:
    cleaned = series.dropna()
    if cleaned.empty:
        return None
    return float(cleaned.mean())


def _std_or_none(series: pd.Series) -> float | None:
    cleaned = series.dropna()
    if len(cleaned) < 2:
        return None
    return float(cleaned.std(ddof=0))


def _difference_or_none(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return after - before


def _zscore_or_none(value: float | None, mean_value: float | None, std_value: float | None) -> float | None:
    if value is None or mean_value is None or std_value is None or std_value == 0:
        return None
    return (value - mean_value) / std_value


def _is_unusual(zscore: float | None, threshold: float) -> bool:
    return zscore is not None and abs(zscore) >= threshold


def build_event_study(
    features_by_instrument: dict[str, pd.DataFrame],
    events: pd.DataFrame,
    pre_window: int = 5,
    post_window: int = 5,
    unusual_zscore_threshold: float = 2.0,
) -> pd.DataFrame:
    """Build event-window summaries from FX feature data."""
    if pre_window <= 0 or post_window <= 0:
        raise ValueError("pre_window and post_window must be positive")
    if unusual_zscore_threshold <= 0:
        raise ValueError("unusual_zscore_threshold must be positive")
    _validate_events(events)

    prepared_features: dict[str, pd.DataFrame] = {}
    for instrument, frame in features_by_instrument.items():
        _validate_features(frame)
        prepared = frame.copy()
        prepared["date"] = pd.to_datetime(prepared["date"])
        prepared = prepared.sort_values("date").reset_index(drop=True)
        prepared["abs_log_return"] = prepared["log_return"].abs()
        prepared_features[instrument] = prepared

    prepared_events = events.copy()
    prepared_events["event_date"] = pd.to_datetime(prepared_events["event_date"])

    rows: list[EventWindowResult] = []
    for event in prepared_events.itertuples(index=False):
        instrument = event.instrument
        if instrument not in prepared_features:
            raise ValueError(f"missing features for instrument: {instrument}")

        frame = prepared_features[instrument]
        event_date = pd.Timestamp(event.event_date)
        event_position = frame["date"].searchsorted(event_date, side="left")
        if event_position >= len(frame):
            event_position = len(frame) - 1

        # If the exact event date is not a trading day, use the next available trading day.
        trading_row = frame.iloc[event_position]
        pre_start = max(0, event_position - pre_window)
        post_end = min(len(frame), event_position + post_window + 1)
        pre_frame = frame.iloc[pre_start:event_position]
        post_frame = frame.iloc[event_position + 1 : post_end]
        event_log_return = float(trading_row["log_return"]) if pd.notna(trading_row["log_return"]) else None
        event_abs_log_return = abs(event_log_return) if event_log_return is not None else None
        event_realized_vol_5d = (
            float(trading_row["realized_vol_5d"]) if pd.notna(trading_row["realized_vol_5d"]) else None
        )
        pre_window_mean_abs_return = _mean_or_none(pre_frame["abs_log_return"])
        post_window_mean_abs_return = _mean_or_none(post_frame["abs_log_return"])
        pre_window_mean_vol_5d = _mean_or_none(pre_frame["realized_vol_5d"])
        post_window_mean_vol_5d = _mean_or_none(post_frame["realized_vol_5d"])
        baseline_mean_abs_return = _mean_or_none(frame["abs_log_return"])
        baseline_std_abs_return = _std_or_none(frame["abs_log_return"])
        baseline_mean_vol_5d = _mean_or_none(frame["realized_vol_5d"])
        baseline_std_vol_5d = _std_or_none(frame["realized_vol_5d"])
        event_abs_return_zscore = _zscore_or_none(
            event_abs_log_return,
            baseline_mean_abs_return,
            baseline_std_abs_return,
        )
        event_vol_5d_zscore = _zscore_or_none(
            event_realized_vol_5d,
            baseline_mean_vol_5d,
            baseline_std_vol_5d,
        )

        rows.append(
            EventWindowResult(
                event_id=str(event.event_id),
                requested_event_date=event_date,
                event_date=pd.Timestamp(trading_row["date"]),
                instrument=instrument,
                event_log_return=event_log_return,
                event_abs_log_return=event_abs_log_return,
                event_realized_vol_5d=event_realized_vol_5d,
                pre_window_mean_abs_return=pre_window_mean_abs_return,
                post_window_mean_abs_return=post_window_mean_abs_return,
                pre_window_mean_vol_5d=pre_window_mean_vol_5d,
                post_window_mean_vol_5d=post_window_mean_vol_5d,
                post_vs_pre_abs_return_change=_difference_or_none(
                    post_window_mean_abs_return,
                    pre_window_mean_abs_return,
                ),
                post_vs_pre_vol_5d_change=_difference_or_none(
                    post_window_mean_vol_5d,
                    pre_window_mean_vol_5d,
                ),
                baseline_mean_abs_return=baseline_mean_abs_return,
                baseline_std_abs_return=baseline_std_abs_return,
                event_abs_return_zscore=event_abs_return_zscore,
                baseline_mean_vol_5d=baseline_mean_vol_5d,
                baseline_std_vol_5d=baseline_std_vol_5d,
                event_vol_5d_zscore=event_vol_5d_zscore,
                is_event_abs_return_unusual=_is_unusual(event_abs_return_zscore, unusual_zscore_threshold),
                is_event_vol_unusual=_is_unusual(event_vol_5d_zscore, unusual_zscore_threshold),
            )
        )

    return pd.DataFrame(row.__dict__ for row in rows)
