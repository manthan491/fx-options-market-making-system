from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from fxmm.events import build_event_study, load_event_file, load_fx_feature_files
from fxmm.microstructure import run_simple_market_making_simulation
from fxmm.ml import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ToxicityPolicy,
    build_fill_dataset,
    generate_simulated_fill_records,
    train_toxic_fill_classifier,
)
from fxmm.pricing import FxOptionInputs, FxSmileQuote, build_25_delta_smile, garman_kohlhagen
from fxmm.research import DEFAULT_REGIMES, SimulationParameters, run_regime_comparison_sweep
from fxmm.research import aggregate_strategy_metrics, generate_market_path, summarize_baseline_on_market_path


def _cvar(values: list[float], tail_fraction: float = 0.20) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    tail_count = max(1, int(len(sorted_values) * tail_fraction))
    return float(np.mean(sorted_values[:tail_count]))


def _strategy_report_row(name: str, metrics) -> dict:
    aggregate = aggregate_strategy_metrics(list(metrics), name)
    pnls = [metric.final_pnl for metric in metrics]
    quote_rates = [metric.quote_count / metric.steps for metric in metrics if metric.steps > 0]
    fill_rates = [metric.fill_count / metric.quote_count for metric in metrics if metric.quote_count > 0]
    return {
        "name": name,
        "paths": aggregate.paths,
        "mean_final_pnl": aggregate.mean_final_pnl,
        "pnl_std": aggregate.pnl_std,
        "worst_final_pnl": aggregate.worst_final_pnl,
        "best_final_pnl": aggregate.best_final_pnl,
        "cvar_20": _cvar(pnls, tail_fraction=0.20),
        "positive_pnl_rate": aggregate.positive_pnl_rate,
        "mean_fill_count": aggregate.mean_fill_count,
        "mean_quote_count": aggregate.mean_quote_count,
        "quote_rate": float(np.mean(quote_rates)) if quote_rates else 0.0,
        "fill_rate": float(np.mean(fill_rates)) if fill_rates else 0.0,
        "mean_toxic_fill_rate": aggregate.mean_toxic_fill_rate,
        "mean_toxic_probability": aggregate.mean_toxic_probability,
    }


def _build_backtest_snapshot(regime_summaries, static_metrics_by_regime: dict[str, list]) -> dict:
    static_metrics = []
    inventory_metrics = []
    model_metrics = []
    regime_rows = []

    for regime_summary in regime_summaries:
        regime_name = regime_summary.regime.name
        static_for_regime = static_metrics_by_regime[regime_name]
        inventory_for_regime = [comparison.baseline for comparison in regime_summary.summary.path_comparisons]
        model_for_regime = [comparison.model_aware for comparison in regime_summary.summary.path_comparisons]

        static_metrics.extend(static_for_regime)
        inventory_metrics.extend(inventory_for_regime)
        model_metrics.extend(model_for_regime)
        static_aggregate = aggregate_strategy_metrics(static_for_regime, "static_spread")

        regime_rows.append(
            {
                "regime": regime_name,
                "static_pnl": static_aggregate.mean_final_pnl,
                "inventory_pnl": regime_summary.summary.baseline.mean_final_pnl,
                "ml_pnl": regime_summary.summary.model_aware.mean_final_pnl,
                "ml_minus_inventory": regime_summary.summary.mean_pnl_difference,
                "ml_outperformed_rate": regime_summary.summary.model_outperformed_rate,
                "inventory_toxic_rate": regime_summary.summary.baseline.mean_toxic_fill_rate,
                "ml_toxic_rate": regime_summary.summary.model_aware.mean_toxic_fill_rate,
            }
        )

    strategies = [
        _strategy_report_row("static_spread", static_metrics),
        _strategy_report_row("inventory_aware", inventory_metrics),
        _strategy_report_row("ml_aware", model_metrics),
    ]
    best_strategy = max(strategies, key=lambda row: row["mean_final_pnl"])
    return {
        "strategies": strategies,
        "regimes": regime_rows,
        "headline": {
            "best_strategy": best_strategy["name"],
            "best_mean_pnl": best_strategy["mean_final_pnl"],
            "ml_minus_inventory": strategies[2]["mean_final_pnl"] - strategies[1]["mean_final_pnl"],
            "ml_toxic_rate_change": (
                None
                if strategies[1]["mean_toxic_fill_rate"] is None or strategies[2]["mean_toxic_fill_rate"] is None
                else strategies[2]["mean_toxic_fill_rate"] - strategies[1]["mean_toxic_fill_rate"]
            ),
        },
    }


def _format_depth_levels(levels) -> list[dict[str, float | int | bool]]:
    return [
        {
            "price": level.price,
            "quantity": level.quantity,
            "order_count": level.order_count,
            "has_own_order": level.has_own_order,
        }
        for level in levels
    ]


def _build_trading_snapshot() -> dict:
    run = run_simple_market_making_simulation(
        steps=30,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.08,
        volatility_spread_multiplier=0.50,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=17,
    )
    pnl_path = [step.book_result.pnl.mark_to_market_pnl for step in run.steps]
    position_path = [step.book_result.state.position for step in run.steps]
    last_step = run.steps[-1]
    snapshot = last_step.depth_snapshot

    return {
        "final_pnl": run.final_pnl,
        "final_position": run.final_state.position,
        "final_cash": run.final_state.cash,
        "pnl_path": pnl_path,
        "position_path": position_path,
        "best_bid": snapshot.best_bid,
        "best_ask": snapshot.best_ask,
        "spread": snapshot.spread,
        "last_flow_side": last_step.market_order_side,
        "bids": _format_depth_levels(snapshot.bids),
        "asks": _format_depth_levels(snapshot.asks),
    }


def _build_pricing_snapshot() -> dict:
    inputs = FxOptionInputs(
        spot=17.50,
        strike=17.65,
        time_to_expiry=30 / 365,
        domestic_rate=0.0525,
        foreign_rate=0.0425,
        volatility=0.115,
        option_type="call",
    )
    result = garman_kohlhagen(inputs)
    smile = build_25_delta_smile(
        FxSmileQuote(
            spot=17.50,
            domestic_rate=0.0525,
            foreign_rate=0.0425,
            time_to_expiry=30 / 365,
            atm_vol=0.115,
            risk_reversal_25d=0.018,
            butterfly_25d=0.006,
        )
    )

    return {
        "inputs": {
            "spot": inputs.spot,
            "strike": inputs.strike,
            "time_to_expiry_days": inputs.time_to_expiry * 365,
            "domestic_rate": inputs.domestic_rate,
            "foreign_rate": inputs.foreign_rate,
            "volatility": inputs.volatility,
            "option_type": inputs.option_type,
        },
        "option_price": result.price,
        "delta": result.delta,
        "gamma": result.gamma,
        "vega": result.vega,
        "theta": result.theta,
        "vanna": result.vanna,
        "volga": result.volga,
        "d1": result.d1,
        "d2": result.d2,
        "smile": [
            {
                "label": point.label,
                "strike": point.strike,
                "volatility": point.volatility,
                "option_type": point.option_type,
            }
            for point in smile.points
        ],
    }


def _option_price_for_ml_row(spot: float, strike: float, days: float, volatility: float) -> float:
    return garman_kohlhagen(
        FxOptionInputs(
            spot=spot,
            strike=strike,
            time_to_expiry=days / 365,
            domestic_rate=0.0525,
            foreign_rate=0.0425,
            volatility=volatility,
            option_type="call",
        )
    ).price


def _build_option_ml_snapshot() -> dict:
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(900):
        spot = float(rng.uniform(14.0, 21.0))
        strike = float(rng.uniform(14.0, 21.0))
        days = float(rng.uniform(7.0, 120.0))
        volatility = float(rng.uniform(0.05, 0.35))
        fair_price = _option_price_for_ml_row(spot, strike, days, volatility)
        rows.append(
            {
                "spot": spot,
                "strike": strike,
                "days": days,
                "volatility": volatility,
                "moneyness": spot / strike,
                "fair_price": fair_price,
            }
        )

    frame = pd.DataFrame(rows)
    features = frame[["spot", "strike", "days", "volatility", "moneyness"]]
    target = frame["fair_price"]
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.30, random_state=7)
    model = RandomForestRegressor(n_estimators=80, min_samples_leaf=4, random_state=7)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    scatter_rows = []
    residual_rows = []
    for actual, predicted in list(zip(y_test, predictions))[:120]:
        residual = float(predicted - actual)
        scatter_rows.append({"actual": float(actual), "predicted": float(predicted)})
        residual_rows.append({"actual": float(actual), "residual": residual})

    spot_grid = np.linspace(14.0, 21.0, 13)
    vol_grid = np.linspace(0.05, 0.35, 11)
    surface = []
    for volatility in vol_grid:
        row = []
        for spot in spot_grid:
            row.append(
                {
                    "spot": float(spot),
                    "volatility": float(volatility),
                    "price": _option_price_for_ml_row(float(spot), 17.50, 30.0, float(volatility)),
                }
            )
        surface.append(row)

    return {
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "scatter": scatter_rows,
        "residuals": residual_rows,
        "surface": surface,
    }


def _build_ml_snapshot() -> dict:
    training_data = build_fill_dataset(generate_simulated_fill_records(1_200, seed=21))
    training_result = train_toxic_fill_classifier(training_data, test_size=0.30, random_state=7)
    feature_names = list(
        training_result.model.named_steps["preprocessor"].get_feature_names_out(
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        )
    )
    coefficients = training_result.model.named_steps["classifier"].coef_[0]
    feature_importance = sorted(
        (
            {
                "feature": feature.replace("num__", "").replace("cat__", ""),
                "coefficient": float(coefficient),
                "abs_coefficient": float(abs(coefficient)),
            }
            for feature, coefficient in zip(feature_names, coefficients)
        ),
        key=lambda row: row["abs_coefficient"],
        reverse=True,
    )[:10]
    markout_bins = []
    markout_frame = training_data.copy()
    markout_frame["markout_bucket"] = pd.cut(
        markout_frame["markout_per_unit"],
        bins=[-float("inf"), -2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, float("inf")],
        labels=["<-2", "-2:-1", "-1:-0.25", "-0.25:0", "0:0.25", "0.25:1", "1:2", ">2"],
    )
    for row in markout_frame.groupby("markout_bucket", observed=False).agg(
        fills=("is_toxic", "count"),
        toxic_rate=("is_toxic", "mean"),
        mean_markout_pnl=("markout_pnl", "mean"),
    ).reset_index().itertuples(index=False):
        markout_bins.append(
            {
                "bucket": str(row.markout_bucket),
                "fills": int(row.fills),
                "toxic_rate": float(row.toxic_rate) if pd.notna(row.toxic_rate) else 0.0,
                "mean_markout_pnl": float(row.mean_markout_pnl) if pd.notna(row.mean_markout_pnl) else 0.0,
            }
        )
    policy = ToxicityPolicy(
        widen_threshold=0.20,
        reduce_size_threshold=0.35,
        stop_quoting_threshold=0.50,
        max_spread_multiplier=3.0,
        min_size_multiplier=0.25,
    )
    parameters = SimulationParameters(steps=50)
    regimes = []
    regime_summaries = []
    static_metrics_by_regime = {}
    for regime in DEFAULT_REGIMES:
        static_parameters = SimulationParameters(steps=parameters.steps, volatility=regime.volatility, inventory_skew=0.0)
        static_metrics_by_regime[regime.name] = [
            summarize_baseline_on_market_path(
                generate_market_path(
                    regime=regime,
                    steps=static_parameters.steps,
                    initial_fair_value=static_parameters.fair_value,
                    seed=seed,
                ),
                static_parameters,
                name="static_spread",
            )
            for seed in range(12)
        ]
        summary = run_regime_comparison_sweep(
            model=training_result.model,
            regime=regime,
            seeds=range(12),
            parameters=parameters,
            toxicity_policy=policy,
        )
        regime_summaries.append(summary)
        regimes.append(
            {
                "name": regime.name,
                "baseline_pnl": summary.summary.baseline.mean_final_pnl,
                "model_pnl": summary.summary.model_aware.mean_final_pnl,
                "pnl_diff": summary.summary.mean_pnl_difference,
                "outperformed_rate": summary.summary.model_outperformed_rate,
                "model_quotes": summary.summary.model_aware.mean_quote_count,
                "model_toxic_probability": summary.summary.model_aware.mean_toxic_probability,
            }
        )

    return {
        "accuracy": training_result.accuracy,
        "precision": training_result.precision,
        "recall": training_result.recall,
        "roc_auc": training_result.roc_auc,
        "brier_score": training_result.brier_score,
        "confusion_matrix": training_result.confusion_matrix,
        "feature_importance": feature_importance,
        "markout_bins": markout_bins,
        "thresholds": [
            {
                "threshold": metric.threshold,
                "precision": metric.precision,
                "recall": metric.recall,
                "false_positive_rate": metric.false_positive_rate,
                "predicted_toxic_rate": metric.predicted_toxic_rate,
            }
            for metric in training_result.threshold_metrics
        ],
        "regimes": regimes,
        "backtest": _build_backtest_snapshot(regime_summaries, static_metrics_by_regime),
    }


def _regime_from_vol(value: float, quiet_cutoff: float, stress_cutoff: float) -> str:
    if value <= quiet_cutoff:
        return "quiet"
    if value >= stress_cutoff:
        return "stress"
    return "normal"


def _build_real_fx_calibration_snapshot(project_root: Path) -> dict:
    feature_paths = {
        "USD/MXN": project_root / "data" / "processed" / "fx" / "DEXMXUS_features.csv",
        "USD/CAD": project_root / "data" / "processed" / "fx" / "DEXCAUS_features.csv",
    }
    event_path = project_root / "data" / "raw" / "events" / "world_cup_2026_events.csv"
    event_rows = []
    if event_path.exists():
        events = pd.read_csv(event_path)
        for row in events.itertuples(index=False):
            event_rows.append(
                {
                    "event_id": row.event_id,
                    "event_date": str(pd.Timestamp(row.event_date).date()),
                    "instrument": row.instrument,
                    "country": row.country,
                    "event_type": row.event_type,
                }
            )

    instruments = []
    combined_recent_rows = []
    for label, path in feature_paths.items():
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").dropna(subset=["log_return", "realized_vol_5d", "realized_vol_20d"])
        if frame.empty:
            continue
        quiet_cutoff = float(frame["realized_vol_20d"].quantile(0.33))
        stress_cutoff = float(frame["realized_vol_20d"].quantile(0.80))
        latest = frame.iloc[-1]
        latest_regime = _regime_from_vol(float(latest["realized_vol_20d"]), quiet_cutoff, stress_cutoff)
        recent = frame.tail(260).copy()
        recent["instrument"] = label
        recent["regime"] = recent["realized_vol_20d"].apply(lambda value: _regime_from_vol(float(value), quiet_cutoff, stress_cutoff))
        combined_recent_rows.extend(
            {
                "date": str(row.date.date()),
                "instrument": row.instrument,
                "spot": float(row.value),
                "log_return": float(row.log_return),
                "realized_vol_5d": float(row.realized_vol_5d),
                "realized_vol_20d": float(row.realized_vol_20d),
                "regime": row.regime,
            }
            for row in recent.itertuples(index=False)
        )
        instruments.append(
            {
                "instrument": label,
                "latest_date": str(latest["date"].date()),
                "latest_spot": float(latest["value"]),
                "latest_realized_vol_5d": float(latest["realized_vol_5d"]),
                "latest_realized_vol_20d": float(latest["realized_vol_20d"]),
                "mean_realized_vol_20d": float(frame["realized_vol_20d"].mean()),
                "quiet_cutoff": quiet_cutoff,
                "stress_cutoff": stress_cutoff,
                "latest_regime": latest_regime,
            }
        )

    return {
        "instruments": instruments,
        "recent_rows": combined_recent_rows,
        "events": event_rows,
    }


def _build_fill_cloud_snapshot() -> dict:
    frame = build_fill_dataset(generate_simulated_fill_records(900, seed=101))
    sample = frame.sample(n=min(450, len(frame)), random_state=7)
    points = []
    for row in sample.itertuples(index=False):
        points.append(
            {
                "spread": float(row.spread),
                "inventory": float(row.inventory),
                "markout_pnl": float(row.markout_pnl),
                "volatility": float(row.volatility),
                "book_imbalance": float(row.book_imbalance),
                "is_toxic": bool(row.is_toxic),
                "fill_side": row.fill_side,
            }
        )

    toxic_rate = float(frame["is_toxic"].mean()) if not frame.empty else 0.0
    return {
        "points": points,
        "toxic_rate": toxic_rate,
        "rows": int(len(frame)),
        "mean_markout_pnl": float(frame["markout_pnl"].mean()) if not frame.empty else 0.0,
    }


def _build_event_snapshot(project_root: Path) -> dict:
    event_path = project_root / "data" / "raw" / "events" / "world_cup_2026_events.csv"
    feature_paths = {
        "DEXMXUS": project_root / "data" / "processed" / "fx" / "DEXMXUS_features.csv",
        "DEXCAUS": project_root / "data" / "processed" / "fx" / "DEXCAUS_features.csv",
    }
    if not event_path.exists() or not all(path.exists() for path in feature_paths.values()):
        return {"rows": [], "unusual_count": 0}

    events = load_event_file(event_path)
    features = load_fx_feature_files(feature_paths)
    event_study = build_event_study(features, events, pre_window=5, post_window=5)
    rows = []
    for row in event_study.itertuples(index=False):
        rows.append(
            {
                "event_id": row.event_id,
                "instrument": row.instrument,
                "event_date": str(pd.Timestamp(row.event_date).date()),
                "event_log_return": row.event_log_return,
                "event_abs_return_zscore": row.event_abs_return_zscore,
                "event_vol_5d_zscore": row.event_vol_5d_zscore,
                "is_event_abs_return_unusual": bool(row.is_event_abs_return_unusual),
                "is_event_vol_unusual": bool(row.is_event_vol_unusual),
            }
        )

    unusual_count = sum(1 for row in rows if row["is_event_abs_return_unusual"] or row["is_event_vol_unusual"])
    return {"rows": rows, "unusual_count": unusual_count}


def build_dashboard_data(project_root: str | Path) -> dict:
    root = Path(project_root)
    ml_snapshot = _build_ml_snapshot()
    backtest_snapshot = ml_snapshot.pop("backtest")
    return {
        "title": "FX Options Market-Making Research Dashboard",
        "trading": _build_trading_snapshot(),
        "pricing": _build_pricing_snapshot(),
        "option_ml": _build_option_ml_snapshot(),
        "ml": ml_snapshot,
        "backtest": backtest_snapshot,
        "fill_cloud": _build_fill_cloud_snapshot(),
        "real_fx": _build_real_fx_calibration_snapshot(root),
        "events": _build_event_snapshot(root),
    }
