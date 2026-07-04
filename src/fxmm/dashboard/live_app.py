from pathlib import Path
from random import Random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html

from fxmm.dashboard.data import build_dashboard_data
from fxmm.deployment import PaperDeploymentConfig, build_paper_deployment_result
from fxmm.market_making import Fill, InventoryState, QuoteInputs, QuoteResult, apply_fill, make_inventory_volatility_quote, mark_to_market
from fxmm.ml import ToxicityPolicy, quote_decision_from_toxic_probability
from fxmm.pricing import FxOptionInputs, garman_kohlhagen


PLOTLY_TEMPLATE = "plotly_dark"
DEFAULT_DOMESTIC_RATE = 0.0525
DEFAULT_FOREIGN_RATE = 0.0425


def _figure_layout(title: str, height: int = 320) -> dict:
    return {
        "title": {"text": title, "font": {"size": 14}},
        "template": PLOTLY_TEMPLATE,
        "height": height,
        "margin": {"l": 42, "r": 24, "t": 48, "b": 42},
        "paper_bgcolor": "#101820",
        "plot_bgcolor": "#091016",
        "font": {"color": "#dce5e8", "size": 11},
        "hovermode": "closest",
        "transition": {"duration": 520, "easing": "cubic-in-out"},
        "uirevision": title,
    }


def build_price_surface_figure(option_ml: dict) -> go.Figure:
    surface = option_ml["surface"]
    spots = [cell["spot"] for cell in surface[0]]
    vols = [row[0]["volatility"] for row in surface]
    prices = [[cell["price"] for cell in row] for row in surface]

    fig = go.Figure(
        data=[
            go.Surface(
                x=spots,
                y=[vol * 100 for vol in vols],
                z=prices,
                colorscale="Viridis",
                contours={"z": {"show": True, "usecolormap": True, "highlightcolor": "#d8a24a"}},
                colorbar={"title": "price"},
            )
        ]
    )
    fig.update_layout(**_figure_layout("3D GK Option Price Surface", height=430))
    fig.update_scenes(
        xaxis_title="spot",
        yaxis_title="vol %",
        zaxis_title="price",
        bgcolor="#091016",
        xaxis={"gridcolor": "#22313d"},
        yaxis={"gridcolor": "#22313d"},
        zaxis={"gridcolor": "#22313d"},
    )
    return fig


def build_surface_heatmap_figure(option_ml: dict) -> go.Figure:
    surface = option_ml["surface"]
    spots = [cell["spot"] for cell in surface[0]]
    vols = [row[0]["volatility"] * 100 for row in surface]
    prices = [[cell["price"] for cell in row] for row in surface]
    fig = go.Figure(data=[go.Heatmap(x=spots, y=vols, z=prices, colorscale="Tealgrn")])
    fig.update_layout(**_figure_layout("2D Price Surface Heatmap"))
    fig.update_xaxes(title="spot")
    fig.update_yaxes(title="vol %")
    return fig


def build_prediction_scatter_figure(option_ml: dict) -> go.Figure:
    frame = pd.DataFrame(option_ml["scatter"])
    low = min(frame["actual"].min(), frame["predicted"].min())
    high = max(frame["actual"].max(), frame["predicted"].max())
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame["actual"],
            y=frame["predicted"],
            mode="markers",
            marker={"color": "#43c6db", "size": 6, "opacity": 0.72},
            name="test options",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            line={"color": "#d8a24a", "dash": "dash"},
            name="perfect prediction",
        )
    )
    fig.update_layout(**_figure_layout("ML Predicted Price vs GK Fair Price"))
    fig.update_xaxes(title="GK fair price")
    fig.update_yaxes(title="ML predicted price")
    return fig


def build_residual_figure(option_ml: dict) -> go.Figure:
    frame = pd.DataFrame(option_ml["residuals"][:80]).reset_index()
    colors = ["#67d17a" if value >= 0 else "#ec7063" for value in frame["residual"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=frame["index"],
                y=frame["residual"],
                marker={"color": colors},
                name="prediction residual",
            )
        ]
    )
    fig.add_hline(y=0, line_color="#314451")
    fig.update_layout(**_figure_layout("Prediction Residuals", height=260))
    fig.update_xaxes(title="sample")
    fig.update_yaxes(title="predicted - fair")
    return fig


def build_pnl_figure(trading: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=trading["pnl_path"],
            mode="lines+markers",
            line={"color": "#67d17a", "width": 3, "shape": "spline", "smoothing": 0.7},
            marker={"size": 5},
            name="mark-to-market PnL",
        )
    )
    fig.update_layout(**_figure_layout("Live PnL Path", height=300))
    fig.update_xaxes(title="simulation step")
    fig.update_yaxes(title="PnL")
    return fig


def build_order_book_figure(trading: dict) -> go.Figure:
    bid_prices = [level["price"] for level in trading["bids"]]
    bid_qty = [level["quantity"] for level in trading["bids"]]
    ask_prices = [level["price"] for level in trading["asks"]]
    ask_qty = [level["quantity"] for level in trading["asks"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=bid_qty, y=bid_prices, orientation="h", marker_color="#67d17a", name="bids"))
    fig.add_trace(go.Bar(x=ask_qty, y=ask_prices, orientation="h", marker_color="#ec7063", name="asks"))
    fig.update_layout(**_figure_layout("Order Book Depth", height=300), barmode="group")
    fig.update_xaxes(title="quantity")
    fig.update_yaxes(title="price")
    return fig


def build_smile_figure(pricing: dict) -> go.Figure:
    smile = sorted(pricing["smile"], key=lambda item: item["strike"])
    fig = go.Figure(
        data=[
            go.Scatter(
                x=[point["strike"] for point in smile],
                y=[point["volatility"] * 100 for point in smile],
                mode="lines+markers+text",
                text=[point["label"] for point in smile],
                textposition="bottom center",
                line={"color": "#43c6db", "width": 3, "shape": "spline", "smoothing": 0.65},
                marker={"size": 9, "color": "#43c6db"},
                name="25D smile",
            )
        ]
    )
    fig.update_layout(**_figure_layout("25D FX Vol Smile", height=300))
    fig.update_xaxes(title="strike")
    fig.update_yaxes(title="implied vol %")
    return fig


def build_real_fx_vol_figure(real_fx: dict) -> go.Figure:
    rows = real_fx.get("recent_rows", [])
    fig = go.Figure()
    for instrument in sorted({row["instrument"] for row in rows}):
        subset = [row for row in rows if row["instrument"] == instrument]
        fig.add_trace(
            go.Scatter(
                x=[row["date"] for row in subset],
                y=[row["realized_vol_20d"] * 100 for row in subset],
                mode="lines",
                name=f"{instrument} 20d vol",
            )
        )
    for event in real_fx.get("events", []):
        instrument = "USD/MXN" if event["instrument"] == "DEXMXUS" else "USD/CAD"
        if instrument in {row["instrument"] for row in rows}:
            fig.add_vline(x=event["event_date"], line_color="#d8a24a", line_dash="dot", opacity=0.45)
    fig.update_layout(**_figure_layout("Real FX Realized Vol Calibration", height=330))
    fig.update_xaxes(title="date")
    fig.update_yaxes(title="20d realized vol %")
    return fig


def build_real_fx_returns_figure(real_fx: dict) -> go.Figure:
    rows = real_fx.get("recent_rows", [])
    color_map = {"quiet": "#43c6db", "normal": "#d8a24a", "stress": "#ec7063"}
    fig = go.Figure()
    for instrument in sorted({row["instrument"] for row in rows}):
        subset = [row for row in rows if row["instrument"] == instrument]
        fig.add_trace(
            go.Scatter(
                x=[row["date"] for row in subset],
                y=[row["log_return"] * 100 for row in subset],
                mode="markers",
                marker={"size": 5, "color": [color_map[row["regime"]] for row in subset], "opacity": 0.76},
                name=f"{instrument} returns",
            )
        )
    fig.update_layout(**_figure_layout("Real FX Returns Colored By Regime", height=330))
    fig.update_xaxes(title="date")
    fig.update_yaxes(title="daily log return %")
    return fig


def build_fill_cloud_figure(fill_cloud: dict) -> go.Figure:
    points = fill_cloud.get("points", [])
    benign = [point for point in points if not point["is_toxic"]]
    toxic = [point for point in points if point["is_toxic"]]
    fig = go.Figure()
    for label, subset, color in [("benign fills", benign, "#43c6db"), ("toxic fills", toxic, "#ec7063")]:
        fig.add_trace(
            go.Scatter3d(
                x=[point["spread"] for point in subset],
                y=[point["inventory"] for point in subset],
                z=[point["markout_pnl"] for point in subset],
                mode="markers",
                marker={"size": 4, "color": color, "opacity": 0.70},
                name=label,
                text=[
                    f"side={point['fill_side']} vol={point['volatility']:.2f} imbalance={point['book_imbalance']:.2f}"
                    for point in subset
                ],
            )
        )
    fig.update_layout(**_figure_layout("3D Fill Data: Spread / Inventory / Markout", height=430))
    fig.update_scenes(
        xaxis_title="spread",
        yaxis_title="inventory",
        zaxis_title="markout PnL",
        bgcolor="#091016",
        xaxis={"gridcolor": "#22313d"},
        yaxis={"gridcolor": "#22313d"},
        zaxis={"gridcolor": "#22313d"},
    )
    return fig


def build_confusion_matrix_figure(ml: dict) -> go.Figure:
    matrix = ml["confusion_matrix"]
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=matrix,
                x=["pred benign", "pred toxic"],
                y=["actual benign", "actual toxic"],
                colorscale="Tealgrn",
                text=matrix,
                texttemplate="%{text}",
                showscale=False,
            )
        ]
    )
    fig.update_layout(**_figure_layout("Toxic Classifier Confusion Matrix", height=300))
    return fig


def build_threshold_tradeoff_figure(ml: dict) -> go.Figure:
    thresholds = ml["thresholds"]
    fig = go.Figure()
    for key, label, color in [
        ("precision", "precision", "#43c6db"),
        ("recall", "recall", "#67d17a"),
        ("false_positive_rate", "false positive rate", "#ec7063"),
        ("predicted_toxic_rate", "predicted toxic rate", "#d8a24a"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[row["threshold"] for row in thresholds],
                y=[row[key] for row in thresholds],
                mode="lines+markers",
                name=label,
                line={"color": color, "width": 2},
            )
        )
    fig.update_layout(**_figure_layout("Threshold Tradeoff", height=300))
    fig.update_xaxes(title="toxic probability threshold")
    fig.update_yaxes(title="rate", tickformat=".0%")
    return fig


def build_feature_importance_figure(ml: dict) -> go.Figure:
    features = list(reversed(ml["feature_importance"]))
    colors = ["#67d17a" if row["coefficient"] >= 0 else "#ec7063" for row in features]
    fig = go.Figure(
        data=[
            go.Bar(
                x=[row["coefficient"] for row in features],
                y=[row["feature"] for row in features],
                orientation="h",
                marker={"color": colors},
                name="logistic coefficient",
            )
        ]
    )
    fig.add_vline(x=0, line_color="#314451")
    fig.update_layout(**_figure_layout("Feature Importance: Toxic-Fill Classifier", height=360), showlegend=False)
    fig.update_xaxes(title="coefficient")
    fig.update_yaxes(title="")
    return fig


def build_markout_validation_figure(ml: dict) -> go.Figure:
    rows = ml["markout_bins"]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[row["bucket"] for row in rows],
            y=[row["fills"] for row in rows],
            marker={"color": "#43c6db"},
            name="fill count",
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[row["bucket"] for row in rows],
            y=[row["toxic_rate"] for row in rows],
            mode="lines+markers",
            line={"color": "#ec7063", "width": 3},
            name="toxic rate",
            yaxis="y2",
        )
    )
    fig.update_layout(
        **_figure_layout("Markout Validation: Bad Fills Move Against Us", height=320),
        yaxis={"title": "fill count"},
        yaxis2={"title": "toxic rate", "overlaying": "y", "side": "right", "tickformat": ".0%"},
    )
    fig.update_xaxes(title="markout per unit bucket")
    return fig


def build_backtest_strategy_figure(backtest: dict) -> go.Figure:
    rows = backtest["strategies"]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[row["name"] for row in rows],
            y=[row["mean_final_pnl"] for row in rows],
            marker={"color": ["#8b9bab", "#43c6db", "#67d17a"]},
            name="mean pnl",
            customdata=[[row["cvar_20"], row["fill_rate"], row["mean_toxic_fill_rate"]] for row in rows],
            hovertemplate=(
                "%{x}<br>mean pnl %{y:.3f}<br>CVaR20 %{customdata[0]:.3f}"
                "<br>fill rate %{customdata[1]:.1%}<br>toxic rate %{customdata[2]:.1%}<extra></extra>"
            ),
        )
    )
    fig.update_layout(**_figure_layout("Backtest: Strategy Mean PnL", height=320), showlegend=False)
    fig.update_yaxes(title="mean final PnL")
    return fig


def build_backtest_regime_figure(backtest: dict) -> go.Figure:
    rows = backtest["regimes"]
    fig = go.Figure()
    for key, label, color in [
        ("static_pnl", "static spread", "#8b9bab"),
        ("inventory_pnl", "inventory aware", "#43c6db"),
        ("ml_pnl", "ML aware", "#67d17a"),
    ]:
        fig.add_trace(
            go.Bar(
                x=[row["regime"] for row in rows],
                y=[row[key] for row in rows],
                name=label,
                marker={"color": color},
            )
        )
    fig.update_layout(**_figure_layout("Backtest: Regime PnL Comparison", height=340), barmode="group")
    fig.update_yaxes(title="mean final PnL")
    return fig


def _option_inputs_from_controls(spot: float, strike: float, volatility_pct: float, expiry_days: float) -> FxOptionInputs:
    return FxOptionInputs(
        spot=spot,
        strike=strike,
        time_to_expiry=expiry_days / 365,
        domestic_rate=DEFAULT_DOMESTIC_RATE,
        foreign_rate=DEFAULT_FOREIGN_RATE,
        volatility=volatility_pct / 100,
        option_type="call",
    )


def build_control_snapshot(
    spot: float,
    strike: float,
    volatility_pct: float,
    expiry_days: float,
    inventory: float,
    toxic_threshold: float,
) -> dict:
    option = garman_kohlhagen(_option_inputs_from_controls(spot, strike, volatility_pct, expiry_days))
    fair_value = max(option.price, 0.0001)
    quote = _safe_inventory_volatility_quote(
        QuoteInputs(
            fair_value=fair_value,
            base_half_spread=max(0.001, fair_value * 0.04),
            volatility=volatility_pct / 100,
            volatility_spread_multiplier=max(0.001, fair_value * 0.08),
            inventory=inventory,
            inventory_skew=max(0.0001, fair_value * 0.001),
        )
    )
    moneyness_pressure = min(1.0, abs(spot / strike - 1.0) / 0.12)
    vol_pressure = min(1.0, max(0.0, (volatility_pct - 5.0) / 30.0))
    inventory_pressure = min(1.0, abs(inventory) / 50.0)
    toxic_probability = min(0.99, 0.08 + 0.42 * vol_pressure + 0.28 * inventory_pressure + 0.18 * moneyness_pressure)
    if toxic_probability >= toxic_threshold + 0.20:
        action = "stop quoting"
    elif toxic_probability >= toxic_threshold:
        action = "widen / reduce size"
    else:
        action = "quote normally"

    return {
        "price": option.price,
        "delta": option.delta,
        "gamma": option.gamma,
        "vega": option.vega,
        "theta": option.theta,
        "vanna": option.vanna,
        "volga": option.volga,
        "d1": option.d1,
        "d2": option.d2,
        "quote_bid": quote.bid,
        "quote_ask": quote.ask,
        "quote_mid": quote.mid,
        "half_spread": quote.half_spread,
        "inventory_adjustment": quote.inventory_adjustment,
        "toxic_probability": toxic_probability,
        "action": action,
    }


def build_control_surface_figure(spot: float, strike: float, volatility_pct: float, expiry_days: float) -> go.Figure:
    spot_grid = np.linspace(max(0.1, spot * 0.82), spot * 1.18, 21)
    vol_grid = np.linspace(max(1.0, volatility_pct - 10.0), min(80.0, volatility_pct + 10.0), 17)
    prices = [
        [
            garman_kohlhagen(_option_inputs_from_controls(float(grid_spot), strike, float(grid_vol), expiry_days)).price
            for grid_spot in spot_grid
        ]
        for grid_vol in vol_grid
    ]
    fig = go.Figure(
        data=[
            go.Surface(
                x=spot_grid,
                y=vol_grid,
                z=prices,
                colorscale="Viridis",
                colorbar={"title": "price"},
                name="controlled surface",
            )
        ]
    )
    fig.add_trace(
        go.Scatter3d(
            x=[spot],
            y=[volatility_pct],
            z=[garman_kohlhagen(_option_inputs_from_controls(spot, strike, volatility_pct, expiry_days)).price],
            mode="markers",
            marker={"size": 6, "color": "#d8a24a"},
            name="current option",
        )
    )
    fig.update_layout(**_figure_layout("Controlled 3D Fair-Value Surface", height=430))
    fig.update_scenes(
        xaxis_title="spot",
        yaxis_title="vol %",
        zaxis_title="GK price",
        bgcolor="#091016",
        xaxis={"gridcolor": "#22313d"},
        yaxis={"gridcolor": "#22313d"},
        zaxis={"gridcolor": "#22313d"},
    )
    return fig


def build_quote_control_figure(snapshot: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["bid", "mid", "ask"],
            y=[snapshot["quote_bid"], snapshot["quote_mid"], snapshot["quote_ask"]],
            marker={"color": ["#67d17a", "#43c6db", "#ec7063"]},
            name="option quote",
        )
    )
    fig.add_hline(y=snapshot["price"], line_color="#d8a24a", line_dash="dash", annotation_text="GK fair value")
    fig.update_layout(**_figure_layout("Inventory-Aware Option Quote", height=280), showlegend=False)
    fig.update_yaxes(title="option premium")
    return fig


def _initial_state_from_inventory(inventory: float, fair_value: float) -> InventoryState:
    return InventoryState(position=inventory, cash=-inventory * fair_value)


def _safe_inventory_volatility_quote(inputs: QuoteInputs) -> QuoteResult:
    fair_value = max(float(inputs.fair_value), 0.0001)
    inventory_size = max(abs(float(inputs.inventory)), 1.0)
    for shrink in [1.0, 0.65, 0.40, 0.20]:
        max_quote_component = fair_value * 0.20
        try:
            return make_inventory_volatility_quote(
                QuoteInputs(
                    fair_value=fair_value,
                    base_half_spread=max(0.000001, min(inputs.base_half_spread * shrink, max_quote_component)),
                    volatility=inputs.volatility,
                    volatility_spread_multiplier=min(inputs.volatility_spread_multiplier * shrink, max_quote_component),
                    inventory=inputs.inventory,
                    inventory_skew=min(inputs.inventory_skew * shrink, max_quote_component / inventory_size),
                )
            )
        except ValueError:
            continue
    safe_half_spread = max(0.000001, min(fair_value * 0.01, fair_value * 0.20))
    return QuoteResult(
        bid=max(0.000001, fair_value - safe_half_spread),
        ask=max(0.000002, fair_value + safe_half_spread),
        mid=fair_value,
        half_spread=safe_half_spread,
        inventory_adjustment=0.0,
    )


def _synthetic_toxic_probability(volatility_pct: float, inventory: float, order_flow_imbalance: float, same_side_run: int) -> float:
    vol_pressure = min(1.0, max(0.0, (volatility_pct - 5.0) / 30.0))
    inventory_pressure = min(1.0, abs(inventory) / 55.0)
    flow_pressure = min(1.0, abs(order_flow_imbalance))
    run_pressure = min(1.0, same_side_run / 6.0)
    return min(0.99, 0.07 + 0.35 * vol_pressure + 0.22 * inventory_pressure + 0.22 * flow_pressure + 0.14 * run_pressure)


def _live_market_regime(step: int, rows: list[dict], rng: Random) -> dict:
    recent_toxicity = max((row.get("toxic_probability", 0.0) for row in rows[-6:]), default=0.0)
    recent_missed = sum(row.get("missed_quantity", 0.0) for row in rows[-6:])
    roll = rng.random()
    if recent_toxicity > 0.78 or roll < 0.10:
        name = "toxic burst"
    elif recent_missed > 18.0 or roll < 0.22:
        name = "liquidity drought"
    elif step % 17 in {5, 6, 7} or roll < 0.42:
        name = "volatile"
    else:
        name = "normal"

    regimes = {
        "normal": {
            "flow_multiplier": 1.00,
            "toxicity_shift": 0.00,
            "spread_pressure": 1.00,
            "depth_multiplier": 1.00,
            "spot_shock_multiplier": 1.00,
            "burst_probability": 0.14,
            "cancel_rate": 0.16,
            "queue_reprice_multiplier": 1.00,
        },
        "volatile": {
            "flow_multiplier": 1.45,
            "toxicity_shift": 0.08,
            "spread_pressure": 1.22,
            "depth_multiplier": 0.82,
            "spot_shock_multiplier": 1.65,
            "burst_probability": 0.28,
            "cancel_rate": 0.28,
            "queue_reprice_multiplier": 1.20,
        },
        "toxic burst": {
            "flow_multiplier": 2.25,
            "toxicity_shift": 0.20,
            "spread_pressure": 1.55,
            "depth_multiplier": 0.58,
            "spot_shock_multiplier": 2.30,
            "burst_probability": 0.46,
            "cancel_rate": 0.36,
            "queue_reprice_multiplier": 1.55,
        },
        "liquidity drought": {
            "flow_multiplier": 1.18,
            "toxicity_shift": 0.12,
            "spread_pressure": 1.85,
            "depth_multiplier": 0.34,
            "spot_shock_multiplier": 1.35,
            "burst_probability": 0.24,
            "cancel_rate": 0.42,
            "queue_reprice_multiplier": 0.72,
        },
    }
    return {"name": name, **regimes[name]}


def _fair_value_after_flow(fair_value: float, side: str, toxic_probability: float, rng: Random) -> float:
    direction = 1.0 if side == "buy" else -1.0
    toxic_move = direction * toxic_probability * 0.012 * fair_value
    noise = rng.uniform(-0.0025, 0.0025) * fair_value
    return max(0.0001, fair_value + toxic_move + noise)


def _apply_flow_fill(state: InventoryState, side: str, price: float, quantity: float) -> InventoryState:
    fill_side = "sell" if side == "buy" else "buy"
    return apply_fill(state, Fill(side=fill_side, price=price, quantity=quantity))


def run_control_strategy_scenario(
    spot: float,
    strike: float,
    volatility_pct: float,
    expiry_days: float,
    inventory: float,
    toxic_threshold: float,
    steps: int = 45,
    seed: int = 19,
) -> dict:
    rng = Random(seed)
    fair_value = max(garman_kohlhagen(_option_inputs_from_controls(spot, strike, volatility_pct, expiry_days)).price, 0.0001)
    baseline_state = _initial_state_from_inventory(inventory, fair_value)
    risk_state = _initial_state_from_inventory(inventory, fair_value)
    sides: list[str] = []
    rows = []
    policy = ToxicityPolicy(
        widen_threshold=toxic_threshold,
        reduce_size_threshold=min(0.98, toxic_threshold + 0.18),
        stop_quoting_threshold=min(0.99, toxic_threshold + 0.36),
        max_spread_multiplier=3.0,
        min_size_multiplier=0.30,
    )

    for step in range(steps):
        previous_side = sides[-1] if sides else None
        side = "buy" if rng.random() < 0.5 else "sell"
        sides.append(side)
        same_side_run = 1
        for old_side in reversed(sides[:-1]):
            if old_side != side:
                break
            same_side_run += 1
        order_flow_imbalance = sum(1.0 if value == "buy" else -1.0 for value in sides[-6:]) / min(6, len(sides))
        toxic_probability = _synthetic_toxic_probability(volatility_pct, risk_state.position, order_flow_imbalance, same_side_run)
        future_fair_value = _fair_value_after_flow(fair_value, side, toxic_probability, rng)
        base_half_spread = max(0.001, fair_value * 0.04)
        volatility_spread_multiplier = max(0.001, fair_value * 0.08)
        inventory_skew = max(0.0001, fair_value * 0.001)
        flow_quantity = 3.0 + (2.0 if side == previous_side else 0.0)

        baseline_quote = _safe_inventory_volatility_quote(
            QuoteInputs(
                fair_value=fair_value,
                base_half_spread=base_half_spread,
                volatility=volatility_pct / 100,
                volatility_spread_multiplier=volatility_spread_multiplier,
                inventory=baseline_state.position,
                inventory_skew=inventory_skew,
            )
        )
        baseline_fill_price = baseline_quote.ask if side == "buy" else baseline_quote.bid
        baseline_state = _apply_flow_fill(baseline_state, side, baseline_fill_price, flow_quantity)

        decision = quote_decision_from_toxic_probability(toxic_probability, policy)
        if decision.should_quote:
            risk_quote = _safe_inventory_volatility_quote(
                QuoteInputs(
                    fair_value=fair_value,
                    base_half_spread=base_half_spread * decision.spread_multiplier,
                    volatility=volatility_pct / 100,
                    volatility_spread_multiplier=volatility_spread_multiplier,
                    inventory=risk_state.position,
                    inventory_skew=inventory_skew,
                )
            )
            risk_fill_quantity = flow_quantity * decision.size_multiplier
            risk_fill_price = risk_quote.ask if side == "buy" else risk_quote.bid
            risk_state = _apply_flow_fill(risk_state, side, risk_fill_price, risk_fill_quantity)

        baseline_pnl = mark_to_market(baseline_state, future_fair_value).mark_to_market_pnl
        risk_pnl = mark_to_market(risk_state, future_fair_value).mark_to_market_pnl
        rows.append(
            {
                "step": step,
                "side": side,
                "fair_value": fair_value,
                "future_fair_value": future_fair_value,
                "toxic_probability": toxic_probability,
                "baseline_pnl": baseline_pnl,
                "risk_pnl": risk_pnl,
                "baseline_inventory": baseline_state.position,
                "risk_inventory": risk_state.position,
                "spread_multiplier": decision.spread_multiplier,
                "size_multiplier": decision.size_multiplier,
                "should_quote": decision.should_quote,
            }
        )
        fair_value = future_fair_value

    final = rows[-1]
    skipped_quotes = sum(1 for row in rows if not row["should_quote"])
    return {
        "rows": rows,
        "final_baseline_pnl": final["baseline_pnl"],
        "final_risk_pnl": final["risk_pnl"],
        "pnl_diff": final["risk_pnl"] - final["baseline_pnl"],
        "final_baseline_inventory": final["baseline_inventory"],
        "final_risk_inventory": final["risk_inventory"],
        "skipped_quotes": skipped_quotes,
        "mean_toxic_probability": sum(row["toxic_probability"] for row in rows) / len(rows),
    }


def build_strategy_pnl_figure(scenario: dict) -> go.Figure:
    rows = scenario["rows"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[row["step"] for row in rows],
            y=[row["baseline_pnl"] for row in rows],
            mode="lines",
            line={"color": "#7f919a", "width": 2, "shape": "spline", "smoothing": 0.65},
            name="baseline",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[row["step"] for row in rows],
            y=[row["risk_pnl"] for row in rows],
            mode="lines",
            line={"color": "#67d17a", "width": 3, "shape": "spline", "smoothing": 0.65},
            name="risk-aware",
        )
    )
    fig.update_layout(**_figure_layout("Scenario PnL: Baseline vs Risk-Aware MM", height=320))
    fig.update_xaxes(title="step")
    fig.update_yaxes(title="PnL")
    return fig


def build_strategy_inventory_figure(scenario: dict) -> go.Figure:
    rows = scenario["rows"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[row["step"] for row in rows],
            y=[row["baseline_inventory"] for row in rows],
            mode="lines",
            line={"color": "#7f919a", "width": 2, "shape": "spline", "smoothing": 0.65},
            name="baseline inventory",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[row["step"] for row in rows],
            y=[row["risk_inventory"] for row in rows],
            mode="lines",
            line={"color": "#43c6db", "width": 3, "shape": "spline", "smoothing": 0.65},
            name="risk-aware inventory",
        )
    )
    fig.update_layout(**_figure_layout("Scenario Inventory", height=300))
    fig.update_xaxes(title="step")
    fig.update_yaxes(title="position")
    return fig


def build_strategy_toxicity_figure(scenario: dict) -> go.Figure:
    rows = scenario["rows"]
    colors = ["#ec7063" if not row["should_quote"] else "#d8a24a" if row["spread_multiplier"] > 1.0 else "#43c6db" for row in rows]
    fig = go.Figure(
        data=[
            go.Bar(
                x=[row["step"] for row in rows],
                y=[row["toxic_probability"] for row in rows],
                marker={"color": colors},
                name="toxic probability",
            )
        ]
    )
    fig.update_layout(**_figure_layout("Toxic-Flow Probability And Quote Action", height=300), showlegend=False)
    fig.update_xaxes(title="step")
    fig.update_yaxes(title="toxic probability", tickformat=".0%")
    return fig


REGIME_COLORS = {
    "tight": "#67d17a",
    "normal": "#43c6db",
    "wide": "#d8a24a",
    "stopped": "#ec7063",
}
REGIME_ORDER = ["tight", "normal", "wide", "stopped"]

MARKET_REGIME_COLORS = {
    "normal": "#43c6db",
    "volatile": "#d8a24a",
    "toxic burst": "#ec7063",
    "liquidity drought": "#8b9bab",
}


def _quote_regime(row: dict) -> str:
    if not row["should_quote"]:
        return "stopped"
    if row["spread_multiplier"] > 1.08:
        return "wide"
    if row["toxic_probability"] < 0.24 and row["size_multiplier"] >= 0.95:
        return "tight"
    return "normal"


def _scenario_fill_rows(scenario: dict) -> list[dict]:
    fill_rows = []
    for row in scenario["rows"]:
        regime = _quote_regime(row)
        quoted_volume = 5.0 * row["size_multiplier"] if row["should_quote"] else 0.0
        flow_pressure = 1.0 + min(0.60, row["toxic_probability"])
        fill_volume = quoted_volume * flow_pressure
        fill_rows.append(
            {
                **row,
                "regime": regime,
                "quoted_volume": quoted_volume,
                "fill_volume": fill_volume,
                "markout": row["future_fair_value"] - row["fair_value"],
            }
        )
    return fill_rows


def build_quote_regime_fill_figure(scenario: dict) -> go.Figure:
    rows = _scenario_fill_rows(scenario)
    fig = go.Figure()
    for regime in REGIME_ORDER:
        subset = [row for row in rows if row["regime"] == regime]
        if not subset:
            continue
        fig.add_trace(
            go.Bar(
                x=[row["step"] for row in subset],
                y=[row["fill_volume"] for row in subset],
                marker={"color": REGIME_COLORS[regime]},
                name=regime,
                customdata=[
                    [row["toxic_probability"], row["spread_multiplier"], row["size_multiplier"], row["side"]]
                    for row in subset
                ],
                hovertemplate=(
                    "tick %{x}<br>fill volume %{y:.2f}<br>toxic p %{customdata[0]:.1%}"
                    "<br>spread x %{customdata[1]:.2f}<br>size x %{customdata[2]:.2f}<br>flow %{customdata[3]}<extra></extra>"
                ),
            )
        )
    fig.update_layout(**_figure_layout("Fill Volume By Quote Regime", height=320), barmode="stack")
    fig.update_xaxes(title="scenario tick")
    fig.update_yaxes(title="simulated filled quantity")
    return fig


def build_quote_regime_regression_figure(scenario: dict) -> go.Figure:
    rows = _scenario_fill_rows(scenario)
    fig = go.Figure()
    for regime in REGIME_ORDER:
        subset = [row for row in rows if row["regime"] == regime]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[row["toxic_probability"] for row in subset],
                y=[row["fill_volume"] for row in subset],
                mode="markers",
                marker={
                    "color": REGIME_COLORS[regime],
                    "size": [8 + 5 * row["spread_multiplier"] for row in subset],
                    "opacity": 0.78,
                },
                name=regime,
                customdata=[[row["step"], row["spread_multiplier"], row["markout"]] for row in subset],
                hovertemplate=(
                    "tick %{customdata[0]}<br>toxic p %{x:.1%}<br>fill volume %{y:.2f}"
                    "<br>spread x %{customdata[1]:.2f}<br>markout %{customdata[2]:.5f}<extra></extra>"
                ),
            )
        )

    x = np.array([row["toxic_probability"] for row in rows], dtype=float)
    y = np.array([row["fill_volume"] for row in rows], dtype=float)
    if len(rows) >= 2 and len(set(np.round(x, 8))) > 1:
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(float(x.min()), float(x.max()), 50)
        y_line = slope * x_line + intercept
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                line={"color": "#dce5e8", "width": 3, "dash": "dash"},
                name=f"OLS slope {slope:.2f}",
            )
        )

    fig.update_layout(**_figure_layout("Regression: Toxic Probability vs Fill Volume", height=320))
    fig.update_xaxes(title="toxic probability", tickformat=".0%")
    fig.update_yaxes(title="simulated filled quantity")
    return fig


def build_quote_regime_volume_3d_figure(scenario: dict) -> go.Figure:
    rows = _scenario_fill_rows(scenario)
    regime_to_y = {regime: index for index, regime in enumerate(REGIME_ORDER)}
    steps = [row["step"] for row in rows]
    z = np.zeros((len(REGIME_ORDER), len(rows)))
    for tick_index, row in enumerate(rows):
        regime_index = regime_to_y[row["regime"]]
        volume = row["fill_volume"]
        for regime_offset, regime_weight in [(-1, 0.38), (0, 1.0), (1, 0.38)]:
            y_index = regime_index + regime_offset
            if y_index < 0 or y_index >= len(REGIME_ORDER):
                continue
            for tick_offset, tick_weight in [(-1, 0.28), (0, 1.0), (1, 0.28)]:
                x_index = tick_index + tick_offset
                if x_index < 0 or x_index >= len(rows):
                    continue
                z[y_index][x_index] = max(z[y_index][x_index], volume * regime_weight * tick_weight)

    fig = go.Figure(
        data=[
            go.Surface(
                x=steps,
                y=list(range(len(REGIME_ORDER))),
                z=z,
                colorscale=[
                    [0.0, "#091016"],
                    [0.28, "#173442"],
                    [0.55, "#43c6db"],
                    [0.78, "#d8a24a"],
                    [1.0, "#67d17a"],
                ],
                contours={
                    "z": {"show": True, "usecolormap": True, "highlightcolor": "#dce5e8", "project_z": True},
                    "x": {"show": False},
                    "y": {"show": False},
                },
                colorbar={"title": "volume"},
                name="volume terrain",
                hovertemplate="tick %{x}<br>regime %{y}<br>volume %{z:.2f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(**_figure_layout("3D Quote-Regime Volume Mountain", height=430))
    fig.update_scenes(
        xaxis_title="scenario tick",
        yaxis_title="quote regime",
        zaxis_title="filled volume",
        yaxis={"tickmode": "array", "tickvals": list(range(len(REGIME_ORDER))), "ticktext": REGIME_ORDER, "gridcolor": "#22313d"},
        xaxis={"gridcolor": "#22313d"},
        zaxis={"gridcolor": "#22313d"},
        bgcolor="#091016",
    )
    return fig


def _quote_regime_metric_block(scenario: dict) -> html.Div:
    rows = _scenario_fill_rows(scenario)
    total_volume = sum(row["fill_volume"] for row in rows)
    max_spike = max((row["fill_volume"] for row in rows), default=0.0)
    regime_counts = {regime: sum(1 for row in rows if row["regime"] == regime) for regime in REGIME_ORDER}
    return _metric_grid(
        [
            ("Fill Volume", f"{total_volume:.1f}"),
            ("Max Spike", f"{max_spike:.1f}"),
            ("Tight Ticks", str(regime_counts["tight"])),
            ("Normal Ticks", str(regime_counts["normal"])),
            ("Wide Ticks", str(regime_counts["wide"])),
            ("Stopped", str(regime_counts["stopped"])),
        ]
    )


def _live_sim_config(
    spot: float,
    strike: float,
    volatility_pct: float,
    expiry_days: float,
    inventory: float,
    toxic_threshold: float,
) -> dict:
    return {
        "spot": round(float(spot), 4),
        "strike": round(float(strike), 4),
        "volatility_pct": round(float(volatility_pct), 4),
        "expiry_days": round(float(expiry_days), 4),
        "inventory": round(float(inventory), 4),
        "toxic_threshold": round(float(toxic_threshold), 4),
    }


def initialize_live_sim_state(
    spot: float,
    strike: float,
    volatility_pct: float,
    expiry_days: float,
    inventory: float,
    toxic_threshold: float,
    reset_clicks: int = 0,
) -> dict:
    fair_value = max(garman_kohlhagen(_option_inputs_from_controls(spot, strike, volatility_pct, expiry_days)).price, 0.0001)
    return {
        "config": _live_sim_config(spot, strike, volatility_pct, expiry_days, inventory, toxic_threshold),
        "position": float(inventory),
        "cash": -float(inventory) * fair_value,
        "fair_value": fair_value,
        "rows": [],
        "last_side": None,
        "bid_queue_ahead": 0.0,
        "ask_queue_ahead": 0.0,
        "reset_clicks": int(reset_clicks or 0),
    }


def _live_action_label(decision) -> str:
    if not decision.should_quote:
        return "stop quoting"
    if decision.size_multiplier < 1.0:
        return "widen / reduce size"
    if decision.spread_multiplier > 1.0:
        return "widen"
    return "normal quote"


def _build_live_book_levels(
    fair_value: float,
    bid: float,
    ask: float,
    size_multiplier: float,
    toxic_probability: float,
    depth_multiplier: float,
    rng: Random,
) -> tuple[list[dict], list[dict]]:
    depth_pressure = max(0.25, 1.0 - toxic_probability)
    level_gap = max(0.0007, fair_value * (0.010 + 0.006 * toxic_probability))
    top_size = max(0.1, 5.0 * size_multiplier * depth_pressure * depth_multiplier)

    bids = []
    asks = []
    for level in range(5):
        bid_qty = top_size * (1.0 + level * 0.55) * rng.uniform(0.75, 1.35)
        ask_qty = top_size * (1.0 + level * 0.55) * rng.uniform(0.75, 1.35)
        bids.append(
            {
                "level": level + 1,
                "price": max(0.0001, bid - level * level_gap),
                "quantity": bid_qty,
                "orders": max(1, int(round(bid_qty / 1.7))),
            }
        )
        asks.append(
            {
                "level": level + 1,
                "price": ask + level * level_gap,
                "quantity": ask_qty,
                "orders": max(1, int(round(ask_qty / 1.7))),
            }
        )
    return bids, asks


def _queue_ahead_after_reprice(
    current_queue: float,
    previous_price: float | None,
    new_price: float,
    top_depth: float,
    market_regime: dict,
    rng: Random,
) -> float:
    if previous_price is None or abs(previous_price - new_price) > max(0.000001, new_price * 0.0005):
        return max(0.0, top_depth * market_regime["queue_reprice_multiplier"] * rng.uniform(0.45, 1.35))
    cancelled = current_queue * market_regime["cancel_rate"] * rng.uniform(0.35, 1.25)
    return max(0.0, current_queue - cancelled)


def advance_live_sim_state(state: dict) -> dict:
    config = state["config"]
    rows = list(state.get("rows", []))
    step = len(rows)
    fair_value = float(state["fair_value"])
    position = float(state["position"])
    cash = float(state["cash"])
    volatility_pct = float(config["volatility_pct"])
    toxic_threshold = float(config["toxic_threshold"])
    rng = Random(10_000 + step * 37 + int(config["spot"] * 100) + int(config["volatility_pct"] * 10))

    side = "buy" if rng.random() < 0.5 else "sell"
    recent_sides = [row["side"] for row in rows[-5:]] + [side]
    order_flow_imbalance = sum(1.0 if value == "buy" else -1.0 for value in recent_sides) / len(recent_sides)
    same_side_run = 1
    for old_side in reversed(recent_sides[:-1]):
        if old_side != side:
            break
        same_side_run += 1

    market_regime = _live_market_regime(step, rows, rng)
    burst_multiplier = rng.uniform(1.8, 4.8) if rng.random() < market_regime["burst_probability"] else rng.uniform(0.75, 1.45)
    toxic_probability = _synthetic_toxic_probability(volatility_pct, position, order_flow_imbalance, same_side_run)
    toxic_probability = min(0.99, toxic_probability + market_regime["toxicity_shift"])
    if burst_multiplier > 1.8:
        toxic_probability = min(0.99, toxic_probability + rng.uniform(0.08, 0.24))
    policy = ToxicityPolicy(
        widen_threshold=toxic_threshold,
        reduce_size_threshold=min(0.98, toxic_threshold + 0.18),
        stop_quoting_threshold=min(0.99, toxic_threshold + 0.36),
        max_spread_multiplier=3.0,
        min_size_multiplier=0.30,
    )
    decision = quote_decision_from_toxic_probability(toxic_probability, policy)

    base_half_spread = max(0.001, fair_value * 0.04)
    volatility_spread_multiplier = max(0.001, fair_value * 0.08)
    inventory_skew = max(0.0001, fair_value * 0.001)
    quote = _safe_inventory_volatility_quote(
        QuoteInputs(
            fair_value=fair_value,
            base_half_spread=base_half_spread * decision.spread_multiplier * market_regime["spread_pressure"],
            volatility=volatility_pct / 100,
            volatility_spread_multiplier=volatility_spread_multiplier,
            inventory=position,
            inventory_skew=inventory_skew,
        )
    )
    quoted_quantity = 5.0 * decision.size_multiplier * market_regime["depth_multiplier"] if decision.should_quote else 0.0
    previous_bid = rows[-1]["bid"] if rows else None
    previous_ask = rows[-1]["ask"] if rows else None
    visible_top_depth = max(0.1, quoted_quantity + 4.0 * max(0.25, 1.0 - toxic_probability) * market_regime["depth_multiplier"])
    bid_queue_ahead = (
        _queue_ahead_after_reprice(
            float(state.get("bid_queue_ahead", 0.0)),
            previous_bid,
            quote.bid,
            visible_top_depth,
            market_regime,
            rng,
        )
        if decision.should_quote
        else 0.0
    )
    ask_queue_ahead = (
        _queue_ahead_after_reprice(
            float(state.get("ask_queue_ahead", 0.0)),
            previous_ask,
            quote.ask,
            visible_top_depth,
            market_regime,
            rng,
        )
        if decision.should_quote
        else 0.0
    )
    flow_quantity = (2.0 + rng.uniform(0.0, 3.5) + (2.0 if state.get("last_side") == side else 0.0)) * burst_multiplier * market_regime["flow_multiplier"]
    active_queue_ahead = ask_queue_ahead if side == "buy" else bid_queue_ahead
    queue_consumed = min(flow_quantity, active_queue_ahead)
    flow_reaching_our_quote = max(0.0, flow_quantity - active_queue_ahead)
    fill_quantity = min(flow_reaching_our_quote, quoted_quantity)
    missed_quantity = max(0.0, flow_quantity - fill_quantity)
    if side == "buy":
        ask_queue_ahead = max(0.0, ask_queue_ahead - queue_consumed)
    else:
        bid_queue_ahead = max(0.0, bid_queue_ahead - queue_consumed)
    fill_price = quote.ask if side == "buy" else quote.bid
    filled = fill_quantity > 0.0
    if filled:
        updated_state = _apply_flow_fill(InventoryState(position=position, cash=cash), side, fill_price, fill_quantity)
        position = updated_state.position
        cash = updated_state.cash

    future_fair_value = _fair_value_after_flow(fair_value, side, toxic_probability, rng)
    previous_spot = float(rows[-1].get("spot", config["spot"])) if rows else float(config["spot"])
    spot_direction = 1.0 if side == "buy" else -1.0
    spot = max(
        0.0001,
        previous_spot
        + spot_direction * toxic_probability * previous_spot * 0.0009 * min(2.4, burst_multiplier) * market_regime["spot_shock_multiplier"]
        + rng.uniform(-0.0015, 0.0015) * previous_spot * min(2.2, burst_multiplier) * market_regime["spot_shock_multiplier"],
    )
    bid_levels, ask_levels = _build_live_book_levels(
        fair_value,
        quote.bid,
        quote.ask,
        decision.size_multiplier if decision.should_quote else 0.0,
        toxic_probability,
        market_regime["depth_multiplier"],
        rng,
    )
    if bid_levels:
        bid_levels[0]["queue_ahead"] = bid_queue_ahead
        bid_levels[0]["our_quantity"] = quoted_quantity
        bid_levels[0]["quantity"] += bid_queue_ahead + quoted_quantity
        bid_levels[0]["orders"] += 1 if quoted_quantity > 0.0 else 0
    if ask_levels:
        ask_levels[0]["queue_ahead"] = ask_queue_ahead
        ask_levels[0]["our_quantity"] = quoted_quantity
        ask_levels[0]["quantity"] += ask_queue_ahead + quoted_quantity
        ask_levels[0]["orders"] += 1 if quoted_quantity > 0.0 else 0
    pnl = mark_to_market(InventoryState(position=position, cash=cash), future_fair_value).mark_to_market_pnl
    row = {
        "step": step,
        "timestamp": f"T+{step:04d}",
        "spot": spot,
        "side": side,
        "fair_value": fair_value,
        "future_fair_value": future_fair_value,
        "bid": quote.bid,
        "ask": quote.ask,
        "mid": quote.mid,
        "spread": quote.ask - quote.bid,
        "book_bids": bid_levels,
        "book_asks": ask_levels,
        "fill_price": fill_price if filled else None,
        "fill_quantity": fill_quantity,
        "flow_quantity": flow_quantity,
        "flow_reaching_our_quote": flow_reaching_our_quote,
        "quoted_quantity": quoted_quantity,
        "missed_quantity": missed_quantity,
        "queue_ahead": active_queue_ahead,
        "queue_consumed": queue_consumed,
        "bid_queue_ahead": bid_queue_ahead,
        "ask_queue_ahead": ask_queue_ahead,
        "quote_active": decision.should_quote,
        "position": position,
        "cash": cash,
        "pnl": pnl,
        "toxic_probability": toxic_probability,
        "action": _live_action_label(decision),
        "spread_multiplier": decision.spread_multiplier,
        "size_multiplier": decision.size_multiplier,
        "filled": filled,
        "burst_multiplier": burst_multiplier,
        "market_regime": market_regime["name"],
        "depth_multiplier": market_regime["depth_multiplier"],
        "regime_spread_pressure": market_regime["spread_pressure"],
    }
    rows.append(row)
    if len(rows) > 120:
        rows = rows[-120:]

    return {
        **state,
        "position": position,
        "cash": cash,
        "fair_value": future_fair_value,
        "rows": rows,
        "last_side": side,
        "bid_queue_ahead": bid_queue_ahead,
        "ask_queue_ahead": ask_queue_ahead,
    }


def build_live_sim_pnl_figure(state: dict) -> go.Figure:
    rows = state.get("rows", [])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[row["step"] for row in rows],
            y=[row["pnl"] for row in rows],
            mode="lines+markers",
            line={"color": "#67d17a", "width": 3, "shape": "spline", "smoothing": 0.7},
            marker={"size": 5},
            name="live PnL",
        )
    )
    fig.update_layout(**_figure_layout("Live Tick PnL", height=280))
    fig.update_xaxes(title="tick")
    fig.update_yaxes(title="mark-to-market PnL")
    return fig


def build_live_sim_inventory_figure(state: dict) -> go.Figure:
    rows = state.get("rows", [])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[row["step"] for row in rows],
            y=[row["position"] for row in rows],
            mode="lines+markers",
            line={"color": "#43c6db", "width": 3, "shape": "spline", "smoothing": 0.7},
            marker={"size": 5},
            name="inventory",
        )
    )
    fig.update_layout(**_figure_layout("Live Inventory", height=260))
    fig.update_xaxes(title="tick")
    fig.update_yaxes(title="position")
    return fig


def build_live_sim_order_book_figure(state: dict) -> go.Figure:
    rows = state.get("rows", [])
    latest = rows[-1] if rows else None
    fair_value = float(state.get("fair_value", 0.1))
    if latest:
        bid_levels = latest.get("book_bids", [])
        ask_levels = latest.get("book_asks", [])
    else:
        bid_levels = [
            {"price": fair_value * (0.98 - level * 0.01), "quantity": 5.0 + level * 2.0, "orders": level + 1}
            for level in range(5)
        ]
        ask_levels = [
            {"price": fair_value * (1.02 + level * 0.01), "quantity": 5.0 + level * 2.0, "orders": level + 1}
            for level in range(5)
        ]

    bid_prices = [level["price"] for level in bid_levels]
    ask_prices = [level["price"] for level in ask_levels]
    bid_qty = [level["quantity"] for level in bid_levels]
    ask_qty = [level["quantity"] for level in ask_levels]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[-qty for qty in bid_qty],
            y=bid_prices,
            orientation="h",
            marker_color="#67d17a",
            name="bid depth",
            customdata=[[level["orders"], level["quantity"]] for level in bid_levels],
            hovertemplate="bid %{y:.4f}<br>qty %{customdata[1]:.2f}<br>orders %{customdata[0]}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=ask_qty,
            y=ask_prices,
            orientation="h",
            marker_color="#ec7063",
            name="ask depth",
            customdata=[[level["orders"], level["quantity"]] for level in ask_levels],
            hovertemplate="ask %{y:.4f}<br>qty %{customdata[1]:.2f}<br>orders %{customdata[0]}<extra></extra>",
        )
    )
    if latest:
        fig.add_hline(y=latest["mid"], line_color="#d8a24a", line_dash="dot", annotation_text="quote mid")
    fig.update_layout(**_figure_layout("Live Multi-Level Order Book", height=320), barmode="relative")
    fig.update_xaxes(title="quantity")
    fig.update_yaxes(title="option premium")
    return fig


def _live_quote_regime(row: dict) -> str:
    action = row.get("action", "")
    if "stop" in action:
        return "stopped"
    if "widen" in action or row.get("spread_multiplier", 1.0) > 1.08:
        return "wide"
    if row.get("toxic_probability", 1.0) < 0.24 and row.get("size_multiplier", 0.0) >= 0.95:
        return "tight"
    return "normal"


def _maker_markout(row: dict) -> float:
    fill_price = row.get("fill_price")
    if fill_price is None:
        return 0.0
    if row["side"] == "buy":
        return fill_price - row["future_fair_value"]
    return row["future_fair_value"] - fill_price


def build_live_fill_cloud_figure(state: dict) -> go.Figure:
    rows = state.get("rows", [])
    fills = [row for row in rows if row.get("filled")]
    benign = [row for row in fills if row["toxic_probability"] < 0.35]
    toxic = [row for row in fills if row["toxic_probability"] >= 0.35]
    stopped = [row for row in rows if _live_quote_regime(row) == "stopped"]
    fig = go.Figure()
    for label, subset, color in [("benign live fills", benign, "#43c6db"), ("toxic live fills", toxic, "#ec7063")]:
        fig.add_trace(
            go.Scatter3d(
                x=[row["spread"] for row in subset],
                y=[row["position"] for row in subset],
                z=[_maker_markout(row) for row in subset],
                mode="markers",
                marker={
                    "size": [max(4.0, 4.0 + row["fill_quantity"]) for row in subset],
                    "color": color,
                    "opacity": 0.82,
                },
                name=label,
                customdata=[[row["timestamp"], row["fill_quantity"], row["toxic_probability"], _live_quote_regime(row)] for row in subset],
                hovertemplate=(
                    "%{customdata[0]}<br>spread %{x:.4f}<br>inventory %{y:.2f}<br>markout %{z:.5f}"
                    "<br>fill qty %{customdata[1]:.2f}<br>toxic p %{customdata[2]:.1%}<br>regime %{customdata[3]}<extra></extra>"
                ),
            )
        )
    fig.add_trace(
        go.Scatter3d(
            x=[row.get("spread", 0.0) for row in stopped],
            y=[row.get("position", 0.0) for row in stopped],
            z=[abs(row.get("future_fair_value", 0.0) - row.get("fair_value", 0.0)) for row in stopped],
            mode="markers",
            marker={
                "size": [max(4.0, 4.0 + min(row.get("missed_quantity", 0.0), 10.0)) for row in stopped],
                "color": "#d8a24a",
                "opacity": 0.84,
                "symbol": "circle",
            },
            name="stopped quote / missed flow",
            customdata=[
                [row["timestamp"], row.get("missed_quantity", 0.0), row["toxic_probability"], row.get("flow_quantity", 0.0)]
                for row in stopped
            ],
            hovertemplate=(
                "%{customdata[0]}<br>spread %{x:.4f}<br>inventory %{y:.2f}<br>fair move %{z:.5f}"
                "<br>missed qty %{customdata[1]:.2f}<br>flow qty %{customdata[3]:.2f}<br>toxic p %{customdata[2]:.1%}<extra></extra>"
            ),
        )
    )
    fig.update_layout(**_figure_layout("Live 3D Fill Data: Spread / Inventory / Markout", height=430))
    fig.update_scenes(
        xaxis_title="spread",
        yaxis_title="inventory",
        zaxis_title="maker markout",
        bgcolor="#091016",
        xaxis={"gridcolor": "#22313d"},
        yaxis={"gridcolor": "#22313d"},
        zaxis={"gridcolor": "#22313d"},
    )
    return fig


def _live_regime_surface(state: dict, metric: str, title: str, z_title: str, colorscale: list[list]) -> go.Figure:
    rows = state.get("rows", [])[-48:]
    if not rows:
        rows = [{"step": step, "fill_quantity": 0.0, "future_fair_value": state.get("fair_value", 0.0), "fair_value": state.get("fair_value", 0.0), "spread_multiplier": 1.0, "toxic_probability": 0.0, "size_multiplier": 1.0, "action": "normal quote"} for step in range(12)]

    regime_to_y = {regime: index for index, regime in enumerate(REGIME_ORDER)}
    steps = [row["step"] for row in rows]
    z = np.zeros((len(REGIME_ORDER), len(rows)))
    for tick_index, row in enumerate(rows):
        regime_index = regime_to_y[_live_quote_regime(row)]
        if metric == "volume":
            value = row.get("fill_quantity", 0.0)
            if _live_quote_regime(row) == "stopped":
                value = max(value, row.get("missed_quantity", 0.0) * (0.35 + row.get("toxic_probability", 0.0)))
        else:
            price_move = abs(row.get("future_fair_value", 0.0) - row.get("fair_value", 0.0))
            value = price_move * 10_000 * (0.5 + row.get("spread_multiplier", 1.0))
        z[regime_index][tick_index] = value
        if tick_index > 0:
            z[regime_index][tick_index - 1] = max(z[regime_index][tick_index - 1], value * 0.10)
        if tick_index + 1 < len(rows):
            z[regime_index][tick_index + 1] = max(z[regime_index][tick_index + 1], value * 0.10)

    fig = go.Figure(
        data=[
            go.Surface(
                x=steps,
                y=list(range(len(REGIME_ORDER))),
                z=z,
                colorscale=colorscale,
                contours={"z": {"show": True, "usecolormap": True, "project_z": True}},
                colorbar={"title": z_title},
                name=metric,
                hovertemplate="tick %{x}<br>regime %{y}<br>" + z_title + " %{z:.3f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(**_figure_layout(title, height=430))
    fig.update_scenes(
        xaxis_title="live tick",
        yaxis_title="quote regime",
        zaxis_title=z_title,
        yaxis={"tickmode": "array", "tickvals": list(range(len(REGIME_ORDER))), "ticktext": REGIME_ORDER, "gridcolor": "#22313d"},
        xaxis={"gridcolor": "#22313d"},
        zaxis={"gridcolor": "#22313d"},
        bgcolor="#091016",
    )
    return fig


def build_live_quote_regime_momentum_figure(state: dict) -> go.Figure:
    return _live_regime_surface(
        state,
        "momentum",
        "3D Quote-Regime Momentum Sheet",
        "price momentum",
        [[0.0, "#091016"], [0.30, "#142733"], [0.58, "#43c6db"], [0.78, "#d8a24a"], [1.0, "#ec7063"]],
    )


def build_live_quote_regime_volume_figure(state: dict) -> go.Figure:
    return _live_regime_surface(
        state,
        "volume",
        "3D Quote-Regime Volume Mountain",
        "filled volume",
        [[0.0, "#091016"], [0.35, "#173442"], [0.62, "#43c6db"], [0.82, "#d8a24a"], [1.0, "#67d17a"]],
    )


def _live_fill_metric_block(state: dict) -> html.Div:
    rows = state.get("rows", [])
    fills = [row for row in rows if row.get("filled")]
    total_volume = sum(row["fill_quantity"] for row in fills)
    missed_volume = sum(row.get("missed_quantity", 0.0) for row in rows)
    latest = rows[-1] if rows else None
    return _metric_grid(
        [
            ("Live Ticks", str(len(rows))),
            ("Live Fills", str(len(fills))),
            ("Fill Volume", f"{total_volume:.1f}"),
            ("Missed Flow", f"{missed_volume:.1f}"),
            ("Last Regime", _live_quote_regime(latest) if latest else "waiting"),
            ("Queue Ahead", f"{latest.get('queue_ahead', 0.0):.1f}" if latest else "waiting"),
        ]
    )


def _live_sim_metrics(state: dict) -> html.Div:
    rows = state.get("rows", [])
    latest = rows[-1] if rows else None
    if latest is None:
        return _metric_grid(
            [
                ("Ticks", "0"),
                ("PnL", "0.0000"),
                ("Inventory", f"{state['position']:.1f}"),
                ("Fair Value", f"{state['fair_value']:.4f}"),
                ("Toxic P", "n/a"),
                ("Action", "waiting"),
            ]
        )
    return _metric_grid(
        [
            ("Ticks", str(len(rows))),
            ("PnL", f"{latest['pnl']:.4f}"),
            ("Inventory", f"{latest['position']:.1f}"),
            ("Fair Value", f"{latest['future_fair_value']:.4f}"),
            ("Toxic P", f"{latest['toxic_probability'] * 100:.1f}%"),
            ("Action", latest["action"]),
        ]
    )


def _live_feed_strip(state: dict) -> html.Div:
    rows = state.get("rows", [])
    latest = rows[-1] if rows else None
    if latest is None:
        items = [
            ("Tick", "waiting"),
            ("Spot", f"{state['config']['spot']:.4f}"),
            ("Bid / Ask", "- / -"),
            ("Spread", "-"),
            ("Flow", "-"),
            ("Last Fill", "-"),
            ("PnL", "0.0000"),
            ("Status", "warming up"),
        ]
    else:
        fill_text = f"{latest['fill_quantity']:.1f} @ {latest['fill_price']:.4f}" if latest["filled"] else "no fill"
        items = [
            ("Tick", latest["timestamp"]),
            ("Spot", f"{latest['spot']:.4f}"),
            ("Bid / Ask", f"{latest['bid']:.4f} / {latest['ask']:.4f}"),
            ("Spread", f"{latest['spread']:.4f}"),
            ("Flow", f"{latest['side']} {latest.get('flow_quantity', 0.0):.1f}"),
            ("Reached", f"{latest.get('flow_reaching_our_quote', 0.0):.1f}"),
            ("PnL", f"{latest['pnl']:.4f}"),
            ("Regime", latest.get("market_regime", latest["action"])),
        ]
    return html.Div(
        [html.Div([html.Span(label), html.Strong(value)], className="feed-tile") for label, value in items],
        className="live-feed-strip",
    )


def _live_book_ladder(state: dict) -> html.Table:
    latest = state.get("rows", [])[-1] if state.get("rows") else None
    bids = latest.get("book_bids", []) if latest else []
    asks = latest.get("book_asks", []) if latest else []
    ladder_rows = []
    for level in range(max(len(bids), len(asks))):
        bid = bids[level] if level < len(bids) else None
        ask = asks[level] if level < len(asks) else None
        ladder_rows.append(
            html.Tr(
                [
                    html.Td(f"{bid['orders']}" if bid else "-", className="book-bid"),
                    html.Td(f"{bid['quantity']:.2f}" if bid else "-", className="book-bid"),
                    html.Td(f"{bid.get('queue_ahead', 0.0):.2f}" if bid else "-", className="book-bid"),
                    html.Td(f"{bid['price']:.4f}" if bid else "-", className="book-bid"),
                    html.Td(f"{ask['price']:.4f}" if ask else "-", className="book-ask"),
                    html.Td(f"{ask.get('queue_ahead', 0.0):.2f}" if ask else "-", className="book-ask"),
                    html.Td(f"{ask['quantity']:.2f}" if ask else "-", className="book-ask"),
                    html.Td(f"{ask['orders']}" if ask else "-", className="book-ask"),
                ]
            )
        )
    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("bid orders"),
                        html.Th("bid qty"),
                        html.Th("bid queue"),
                        html.Th("bid price"),
                        html.Th("ask price"),
                        html.Th("ask queue"),
                        html.Th("ask qty"),
                        html.Th("ask orders"),
                    ]
                )
            ),
            html.Tbody(ladder_rows),
        ],
        className="book-ladder",
    )


def _live_sim_tape(state: dict) -> html.Table:
    rows = list(reversed(state.get("rows", [])[-8:]))
    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("tick"),
                        html.Th("flow"),
                        html.Th("spot"),
                        html.Th("bid"),
                        html.Th("ask"),
                        html.Th("queue"),
                        html.Th("reached"),
                        html.Th("fill qty"),
                        html.Th("missed"),
                        html.Th("toxic p"),
                        html.Th("pnl"),
                        html.Th("regime"),
                        html.Th("action"),
                    ]
                )
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(row["step"]),
                            html.Td(row["side"]),
                            html.Td(f"{row.get('spot', 0.0):.4f}"),
                            html.Td(f"{row['bid']:.4f}"),
                            html.Td(f"{row['ask']:.4f}"),
                            html.Td(f"{row.get('queue_ahead', 0.0):.1f}"),
                            html.Td(f"{row.get('flow_reaching_our_quote', 0.0):.1f}"),
                            html.Td(f"{row['fill_quantity']:.1f}"),
                            html.Td(f"{row.get('missed_quantity', 0.0):.1f}"),
                            html.Td(f"{row['toxic_probability'] * 100:.1f}%"),
                            html.Td(f"{row['pnl']:.4f}"),
                            html.Td(row.get("market_regime", "-")),
                            html.Td(row["action"]),
                        ]
                    )
                    for row in rows
                ]
            ),
        ]
    )


def _option_pricing_table(snapshot: dict) -> html.Table:
    rows = [
        ("GK fair value", f"{snapshot['price']:.6f}", "model option premium"),
        ("bid", f"{snapshot['quote_bid']:.6f}", "current quote"),
        ("ask", f"{snapshot['quote_ask']:.6f}", "current quote"),
        ("half spread", f"{snapshot['half_spread']:.6f}", "quote risk buffer"),
        ("delta", f"{snapshot['delta']:.6f}", "spot sensitivity"),
        ("gamma", f"{snapshot['gamma']:.6f}", "delta curvature"),
        ("vega", f"{snapshot['vega']:.6f}", "vol sensitivity"),
        ("theta", f"{snapshot['theta']:.6f}", "time decay"),
        ("vanna", f"{snapshot['vanna']:.6f}", "delta-vol cross sensitivity"),
        ("volga", f"{snapshot['volga']:.6f}", "vega curvature"),
        ("d1", f"{snapshot['d1']:.6f}", "pricing z-score"),
        ("d2", f"{snapshot['d2']:.6f}", "exercise z-score"),
    ]
    return html.Table(
        [
            html.Thead(html.Tr([html.Th("field"), html.Th("value"), html.Th("meaning")])),
            html.Tbody([html.Tr([html.Td(name), html.Td(value), html.Td(note)]) for name, value, note in rows]),
        ],
        className="data-table",
    )


def _bid_ask_history_table(state: dict) -> html.Table:
    rows = list(reversed(state.get("rows", [])[-30:]))
    if not rows:
        body = [
            html.Tr(
                [
                    html.Td("waiting"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("-"),
                    html.Td("warming up"),
                ]
            )
        ]
    else:
        body = [
            html.Tr(
                [
                    html.Td(row["timestamp"]),
                    html.Td(f"{row['spot']:.4f}"),
                    html.Td(f"{row['fair_value']:.5f}"),
                    html.Td(f"{row['bid']:.5f}", className="book-bid"),
                    html.Td(f"{row['ask']:.5f}", className="book-ask"),
                    html.Td(f"{row['spread']:.5f}"),
                    html.Td(f"{row.get('flow_quantity', row['fill_quantity']):.1f}"),
                    html.Td(f"{row.get('queue_ahead', 0.0):.1f}"),
                    html.Td(f"{row.get('flow_reaching_our_quote', 0.0):.1f}"),
                    html.Td(f"{row['fill_quantity']:.1f}"),
                    html.Td(f"{row.get('missed_quantity', 0.0):.1f}"),
                    html.Td(f"{row['toxic_probability'] * 100:.1f}%"),
                    html.Td(f"{row.get('burst_multiplier', 1.0):.2f}x"),
                    html.Td(_live_quote_regime(row)),
                ]
            )
            for row in rows
        ]
    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("tick"),
                        html.Th("spot"),
                        html.Th("fair"),
                        html.Th("bid"),
                        html.Th("ask"),
                        html.Th("spread"),
                        html.Th("flow"),
                        html.Th("queue"),
                        html.Th("reached"),
                        html.Th("fill"),
                        html.Th("missed"),
                        html.Th("toxic p"),
                        html.Th("burst"),
                        html.Th("regime"),
                    ]
                )
            ),
            html.Tbody(body),
        ],
        className="data-table",
    )


def _paper_deployment_metrics(state: dict) -> html.Div:
    result = build_paper_deployment_result(state, PaperDeploymentConfig())
    return _metric_grid(
        [
            ("Deploy Status", result.risk.status),
            ("Live Orders", str(len(result.live_orders))),
            ("Fills", str(result.fill_count)),
            ("Rejects", str(result.reject_count)),
            ("PnL", f"{result.risk.pnl:.4f}"),
            ("Notional", f"{result.risk.notional:.4f}"),
        ]
    )


def _paper_order_table(state: dict) -> html.Table:
    result = build_paper_deployment_result(state, PaperDeploymentConfig())
    rows = result.live_orders
    if not rows:
        body = [html.Tr([html.Td("no live paper orders"), html.Td("risk or simulator waiting"), html.Td("-"), html.Td("-"), html.Td("-")])]
    else:
        body = [
            html.Tr(
                [
                    html.Td(order.order_id),
                    html.Td(order.side),
                    html.Td(f"{order.price:.4f}"),
                    html.Td(f"{order.quantity:.1f}"),
                    html.Td(order.status),
                ]
            )
            for order in rows
        ]
    return html.Table(
        [
            html.Thead(html.Tr([html.Th("order id"), html.Th("side"), html.Th("price"), html.Th("qty"), html.Th("status")])),
            html.Tbody(body),
        ]
    )


def _paper_audit_tape(state: dict) -> html.Table:
    result = build_paper_deployment_result(state, PaperDeploymentConfig())
    rows = list(reversed(result.audit_events[-8:]))
    return html.Table(
        [
            html.Thead(html.Tr([html.Th("step"), html.Th("event"), html.Th("message"), html.Th("key fields")])),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(row.step),
                            html.Td(row.event_type),
                            html.Td(row.message),
                            html.Td(_compact_event_fields(row.fields)),
                        ]
                    )
                    for row in rows
                ]
            ),
        ]
    )


def _compact_event_fields(fields: dict[str, Any]) -> str:
    parts = []
    for key in ["bid", "ask", "fill_price", "fill_quantity", "position", "pnl", "toxic_probability"]:
        if key not in fields:
            continue
        value = fields[key]
        if isinstance(value, float):
            parts.append(f"{key}={value:.4f}")
        else:
            parts.append(f"{key}={value}")
    if "breaches" in fields and fields["breaches"]:
        parts.append(f"breaches={','.join(fields['breaches'])}")
    return " | ".join(parts) if parts else "-"


def _paper_deployment_panel(initial_state: dict) -> html.Section:
    return html.Section(
        [
            html.H2("Paper Deployment And Audit"),
            html.Div("Paper mode converts simulated quote decisions into broker-style orders, risk checks, and an audit trail.", className="muted"),
            html.Div(id="paper-deploy-metrics", children=_paper_deployment_metrics(initial_state)),
            html.Div(
                [
                    html.Div([html.H2("Live Paper Orders"), html.Div(id="paper-live-orders", children=_paper_order_table(initial_state))], className="panel nested"),
                    html.Div([html.H2("Audit Tape"), html.Div(id="paper-audit-tape", children=_paper_audit_tape(initial_state))], className="panel nested"),
                ],
                className="double-grid",
            ),
        ],
        className="panel full",
    )


def _live_sim_panel(initial_state: dict) -> html.Section:
    return html.Section(
        [
            html.Div(
                [
                    html.H2("Live Tick Simulation"),
                    html.Button("Reset simulation", id="live-sim-reset", n_clicks=0, className="small-button"),
                ],
                className="panel-title-row",
            ),
            html.Div("This panel updates every second: new flow, quote decision, fill, inventory, and PnL.", className="muted"),
            html.Div(id="live-sim-metrics", children=_live_sim_metrics(initial_state)),
            html.Div(
                [
                    html.Div([html.H2("Live Book Ladder"), html.Div(id="live-book-ladder", children=_live_book_ladder(initial_state))], className="panel nested"),
                    html.Div([html.H2("Live Market Tape"), html.Div(id="live-sim-tape", children=_live_sim_tape(initial_state))], className="panel nested"),
                ],
                className="double-grid",
            ),
            html.Div(
                [
                    dcc.Graph(id="live-sim-pnl", figure=build_live_sim_pnl_figure(initial_state), config={"displayModeBar": True}),
                    dcc.Graph(id="live-sim-inventory", figure=build_live_sim_inventory_figure(initial_state), config={"displayModeBar": True}),
                    dcc.Graph(id="live-sim-book", figure=build_live_sim_order_book_figure(initial_state), config={"displayModeBar": True}),
                ],
                className="triple-grid",
            ),
        ],
        className="panel full live-sim-panel",
    )


def _live_fill_panel(initial_state: dict) -> html.Section:
    return html.Section(
        [
            html.Div(
                [
                    html.H2("3D Fill Data Visual"),
                    html.Button("Reset simulation", id="live-sim-reset", n_clicks=0, className="small-button"),
                ],
                className="panel-title-row",
            ),
            html.Div("Live fills update every second from the paper tick engine: spread, inventory, markout, toxicity, and regime.", className="muted"),
            html.Div(id="live-fill-metrics", children=_live_fill_metric_block(initial_state)),
            dcc.Graph(id="live-fill-cloud-3d", figure=build_live_fill_cloud_figure(initial_state), config={"displayModeBar": True}),
        ],
        id="live-fill-panel",
        className="panel full",
    )


def _market_data_tables_panel(initial_state: dict) -> html.Section:
    initial_snapshot = build_control_snapshot(
        initial_state["config"]["spot"],
        initial_state["config"]["strike"],
        initial_state["config"]["volatility_pct"],
        initial_state["config"]["expiry_days"],
        initial_state["config"]["inventory"],
        initial_state["config"]["toxic_threshold"],
    )
    return html.Section(
        [
            html.H2("Pricing Table And Bid / Ask History"),
            html.Div("Raw desk data: current GK price, Greeks, quote fields, and the live bid/ask tape.", className="muted"),
            html.Div(
                [
                    html.Div([html.H2("Option Pricing Table"), html.Div(id="option-pricing-table", children=_option_pricing_table(initial_snapshot))], className="panel nested"),
                    html.Div([html.H2("Live Bid / Ask History"), html.Div(id="live-bid-ask-history", children=_bid_ask_history_table(initial_state))], className="panel nested"),
                ],
                className="double-grid",
            ),
        ],
        id="market-data-tables-panel",
        className="panel full",
    )


def _live_regime_surface_panel(initial_state: dict) -> html.Section:
    return html.Section(
        [
            html.H2("3D Quote Regime Momentum And Volume"),
            html.Div("Both sheets stay mostly flat until live price movement or filled quantity creates a spike in the active quote regime.", className="muted"),
            html.Div(
                [
                    dcc.Graph(id="live-regime-momentum-3d", figure=build_live_quote_regime_momentum_figure(initial_state), config={"displayModeBar": True}),
                    dcc.Graph(id="live-regime-volume-3d", figure=build_live_quote_regime_volume_figure(initial_state), config={"displayModeBar": True}),
                ],
                className="double-grid",
            ),
        ],
        id="live-regime-surface-panel",
        className="panel full",
    )


def _scenario_metric_block(scenario: dict) -> html.Div:
    return _metric_grid(
        [
            ("Baseline PnL", f"{scenario['final_baseline_pnl']:.4f}"),
            ("Risk PnL", f"{scenario['final_risk_pnl']:.4f}"),
            ("Risk - Base", f"{scenario['pnl_diff']:.4f}"),
            ("Skipped Quotes", str(scenario["skipped_quotes"])),
            ("Risk Inv", f"{scenario['final_risk_inventory']:.1f}"),
            ("Mean Toxic P", f"{scenario['mean_toxic_probability'] * 100:.1f}%"),
        ]
    )


def _strategy_scenario_panel(initial_scenario: dict) -> html.Section:
    return html.Section(
        [
            html.H2("Strategy Scenario Lab"),
            html.Div(id="quote-regime-metrics", children=_quote_regime_metric_block(initial_scenario), className="metric-spacer"),
            html.Div(
                [
                    dcc.Graph(id="scenario-volume-3d", figure=build_quote_regime_volume_3d_figure(initial_scenario), config={"displayModeBar": True}),
                    dcc.Graph(id="scenario-fill-volume", figure=build_quote_regime_fill_figure(initial_scenario), config={"displayModeBar": True}),
                    dcc.Graph(id="scenario-fill-regression", figure=build_quote_regime_regression_figure(initial_scenario), config={"displayModeBar": True}),
                ],
                className="featured-graph-grid",
            ),
            html.Div(id="scenario-metrics", children=_scenario_metric_block(initial_scenario)),
            html.Div(
                [
                    dcc.Graph(id="scenario-pnl", figure=build_strategy_pnl_figure(initial_scenario), config={"displayModeBar": True}),
                    dcc.Graph(id="scenario-inventory", figure=build_strategy_inventory_figure(initial_scenario), config={"displayModeBar": True}),
                    dcc.Graph(id="scenario-toxic", figure=build_strategy_toxicity_figure(initial_scenario), config={"displayModeBar": True}),
                ],
                className="triple-grid",
            ),
        ],
        className="panel full scenario-panel",
    )


def _control_metric_block(snapshot: dict) -> html.Div:
    return _metric_grid(
        [
            ("Fair Value", f"{snapshot['price']:.4f}"),
            ("Delta", f"{snapshot['delta']:.4f}"),
            ("Gamma", f"{snapshot['gamma']:.4f}"),
            ("Vega", f"{snapshot['vega']:.4f}"),
            ("Vanna", f"{snapshot['vanna']:.4f}"),
            ("Volga", f"{snapshot['volga']:.4f}"),
        ]
    )


def _quote_metric_block(snapshot: dict) -> html.Div:
    return _metric_grid(
        [
            ("Bid", f"{snapshot['quote_bid']:.4f}"),
            ("Ask", f"{snapshot['quote_ask']:.4f}"),
            ("Half Spread", f"{snapshot['half_spread']:.4f}"),
            ("Inv Shift", f"{snapshot['inventory_adjustment']:.4f}"),
            ("Toxic P", f"{snapshot['toxic_probability'] * 100:.1f}%"),
            ("Action", snapshot["action"]),
        ]
    )


def _slider(label: str, slider_id: str, minimum: float, maximum: float, step: float, value: float, suffix: str = "") -> html.Div:
    return html.Div(
        [
            html.Div([html.Span(label), html.Strong(id=f"{slider_id}-readout", children=f"{value:g}{suffix}")], className="control-head"),
            dcc.Slider(
                id=slider_id,
                min=minimum,
                max=maximum,
                step=step,
                value=value,
                tooltip={"placement": "bottom", "always_visible": False},
                marks=None,
            ),
        ],
        className="control-card",
    )


def _control_panel() -> html.Section:
    initial_snapshot = build_control_snapshot(17.50, 17.65, 11.5, 30.0, 0.0, 0.35)
    return html.Section(
        [
            html.H2("Live Pricing And Risk Controls"),
            html.Div(
                [
                    _slider("Spot", "spot-control", 14.0, 21.0, 0.05, 17.50),
                    _slider("Strike", "strike-control", 14.0, 21.0, 0.05, 17.65),
                    _slider("Vol", "vol-control", 5.0, 35.0, 0.5, 11.5, "%"),
                    _slider("Expiry", "expiry-control", 7.0, 120.0, 1.0, 30.0, "d"),
                    _slider("Inventory", "inventory-control", -50.0, 50.0, 1.0, 0.0),
                    _slider("Toxic Threshold", "toxic-threshold-control", 0.05, 0.95, 0.01, 0.35),
                ],
                className="control-grid",
            ),
            html.Div(
                [
                    html.Div([html.H2("Fair Value And Greeks"), html.Div(id="control-pricing-metrics", children=_control_metric_block(initial_snapshot))], className="panel nested"),
                    html.Div([html.H2("Quotes And ML Risk"), html.Div(id="control-quote-metrics", children=_quote_metric_block(initial_snapshot))], className="panel nested"),
                ],
                className="control-results",
            ),
            html.Div(id="control-status", className="muted", children="Move a control to recompute fair value, Greeks, quote skew, and toxic-flow action."),
        ],
        className="controls-panel",
    )


def _metric(label: str, value: str) -> html.Div:
    return html.Div([html.Span(label), html.Strong(value)], className="metric")


def _metric_grid(metrics: list[tuple[str, str]]) -> html.Div:
    return html.Div([_metric(label, value) for label, value in metrics], className="metric-grid")


def _graph(graph_id: str, figure: go.Figure, class_name: str = "panel") -> html.Section:
    return html.Section(dcc.Graph(id=graph_id, figure=figure, config={"displayModeBar": True}), className=class_name)


def _pricing_engine_panel(pricing: dict) -> html.Section:
    inputs = pricing["inputs"]
    input_metrics = _metric_grid(
        [
            ("Spot", f"{inputs['spot']:.4f}"),
            ("Strike", f"{inputs['strike']:.4f}"),
            ("Expiry", f"{inputs['time_to_expiry_days']:.0f}d"),
            ("Vol", f"{inputs['volatility'] * 100:.1f}%"),
            ("Domestic r", f"{inputs['domestic_rate'] * 100:.2f}%"),
            ("Foreign r", f"{inputs['foreign_rate'] * 100:.2f}%"),
        ]
    )
    greek_metrics = _metric_grid(
        [
            ("GK Price", f"{pricing['option_price']:.4f}"),
            ("d1", f"{pricing['d1']:.4f}"),
            ("d2", f"{pricing['d2']:.4f}"),
            ("Delta", f"{pricing['delta']:.4f}"),
            ("Gamma", f"{pricing['gamma']:.4f}"),
            ("Vega", f"{pricing['vega']:.4f}"),
            ("Theta", f"{pricing['theta']:.4f}"),
            ("Vanna", f"{pricing['vanna']:.4f}"),
            ("Volga", f"{pricing['volga']:.4f}"),
        ]
    )
    return html.Section(
        [
            html.H2("Option Pricing Engine: Garman-Kohlhagen"),
            html.Div("Inputs feed the FX option pricer; d1/d2 drive price and Greeks.", className="muted"),
            input_metrics,
            html.Div(greek_metrics, className="metric-spacer"),
        ],
        className="panel full",
    )


def _real_fx_panel(real_fx: dict) -> html.Section:
    instruments = real_fx.get("instruments", [])
    metrics = []
    for instrument in instruments:
        metrics.extend(
            [
                (f"{instrument['instrument']} spot", f"{instrument['latest_spot']:.4f}"),
                (f"{instrument['instrument']} 20d vol", f"{instrument['latest_realized_vol_20d'] * 100:.2f}%"),
                (f"{instrument['instrument']} regime", instrument["latest_regime"]),
            ]
        )
    return html.Section(
        [
            html.H2("Real FX Calibration"),
            html.Div("FRED USD/MXN and USD/CAD returns calibrate realized vol and market regimes.", className="muted"),
            _metric_grid(metrics[:6] if metrics else [("Real FX", "missing")]),
            html.Div(
                [
                    dcc.Graph(figure=build_real_fx_vol_figure(real_fx), config={"displayModeBar": True}),
                    dcc.Graph(figure=build_real_fx_returns_figure(real_fx), config={"displayModeBar": True}),
                ],
                className="double-grid",
            ),
        ],
        id="real-fx-panel",
        className="panel full",
    )


def _fill_cloud_panel(fill_cloud: dict) -> html.Section:
    metrics = _metric_grid(
        [
            ("Fill Rows", str(fill_cloud["rows"])),
            ("Toxic Rate", f"{fill_cloud['toxic_rate'] * 100:.1f}%"),
            ("Mean Markout", f"{fill_cloud['mean_markout_pnl']:.4f}"),
        ]
    )
    return html.Section(
        [
            html.H2("3D Fill Data Visual"),
            html.Div("The ML classifier learns toxic vs benign fills from spread, inventory, imbalance, vol, and markout.", className="muted"),
            metrics,
            dcc.Graph(id="fill-cloud-3d", figure=build_fill_cloud_figure(fill_cloud), config={"displayModeBar": True}),
        ],
        id="fill-cloud-panel",
        className="panel full",
    )


def _ml_validation_panel(ml: dict) -> html.Section:
    metrics = _metric_grid(
        [
            ("Accuracy", f"{ml['accuracy'] * 100:.1f}%"),
            ("Precision", f"{ml['precision'] * 100:.1f}%"),
            ("Recall", f"{ml['recall'] * 100:.1f}%"),
            ("ROC-AUC", f"{ml['roc_auc']:.3f}"),
            ("Brier", f"{ml['brier_score']:.3f}"),
        ]
    )
    return html.Section(
        [
            html.H2("ML Explanation And Validation"),
            html.Div("This panel answers: why trust the toxic-flow classifier?", className="muted"),
            metrics,
            html.Div(
                [
                    dcc.Graph(figure=build_confusion_matrix_figure(ml), config={"displayModeBar": True}),
                    dcc.Graph(figure=build_threshold_tradeoff_figure(ml), config={"displayModeBar": True}),
                    dcc.Graph(figure=build_feature_importance_figure(ml), config={"displayModeBar": True}),
                    dcc.Graph(figure=build_markout_validation_figure(ml), config={"displayModeBar": True}),
                ],
                className="quad-grid",
            ),
        ],
        id="ml-validation-panel",
        className="panel full",
    )


def _backtest_report_table(backtest: dict) -> html.Table:
    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("strategy"),
                        html.Th("mean pnl"),
                        html.Th("CVaR20"),
                        html.Th("worst"),
                        html.Th("quote rate"),
                        html.Th("fill rate"),
                        html.Th("toxic fills"),
                    ]
                )
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(row["name"]),
                            html.Td(f"{row['mean_final_pnl']:.4f}"),
                            html.Td(f"{row['cvar_20']:.4f}"),
                            html.Td(f"{row['worst_final_pnl']:.4f}"),
                            html.Td(f"{row['quote_rate'] * 100:.1f}%"),
                            html.Td(f"{row['fill_rate'] * 100:.1f}%"),
                            html.Td("-" if row["mean_toxic_fill_rate"] is None else f"{row['mean_toxic_fill_rate'] * 100:.1f}%"),
                        ]
                    )
                    for row in backtest["strategies"]
                ]
            ),
        ],
        className="data-table",
    )


def _backtest_report_panel(backtest: dict) -> html.Section:
    headline = backtest["headline"]
    toxic_change = headline["ml_toxic_rate_change"]
    metrics = _metric_grid(
        [
            ("Best Strategy", headline["best_strategy"]),
            ("Best Mean PnL", f"{headline['best_mean_pnl']:.4f}"),
            ("ML - Inventory", f"{headline['ml_minus_inventory']:.4f}"),
            ("Toxic Rate Delta", "-" if toxic_change is None else f"{toxic_change * 100:.1f}%"),
        ]
    )
    return html.Section(
        [
            html.H2("Backtest And Risk Report"),
            html.Div("Static spread, inventory-aware, and ML-aware policies are compared across normal, high-vol, toxic-flow, and event-shock regimes.", className="muted"),
            metrics,
            html.Div(
                [
                    dcc.Graph(figure=build_backtest_strategy_figure(backtest), config={"displayModeBar": True}),
                    dcc.Graph(figure=build_backtest_regime_figure(backtest), config={"displayModeBar": True}),
                ],
                className="double-grid",
            ),
            _backtest_report_table(backtest),
        ],
        id="backtest-report-panel",
        className="panel full",
    )


def _quote_regime_panel(scenario: dict) -> html.Section:
    return html.Section(
        [
            html.H2("Quote Regime Fill, Regression, And 3D Volume"),
            html.Div(
                "This isolates the market-making decision: tight/normal/wide/stopped quotes, filled volume, and the toxic-flow regression line.",
                className="muted",
            ),
            _quote_regime_metric_block(scenario),
            html.Div(
                [
                    dcc.Graph(id="quote-regime-volume-3d", figure=build_quote_regime_volume_3d_figure(scenario), config={"displayModeBar": True}),
                    dcc.Graph(figure=build_quote_regime_fill_figure(scenario), config={"displayModeBar": True}),
                    dcc.Graph(figure=build_quote_regime_regression_figure(scenario), config={"displayModeBar": True}),
                ],
                className="featured-graph-grid",
            ),
        ],
        id="quote-regime-panel",
        className="panel full",
    )


def _stage_components(data: dict) -> list[tuple[str, Any]]:
    option_ml = data["option_ml"]
    ml = data["ml"]
    backtest = data["backtest"]
    real_fx = data["real_fx"]
    events = data["events"]

    ml_metrics = _metric_grid(
        [
            ("RF RMSE", f"{option_ml['rmse']:.4f}"),
            ("RF MAE", f"{option_ml['mae']:.4f}"),
            ("RF R2", f"{option_ml['r2']:.4f}"),
            ("Toxic ROC-AUC", f"{ml['roc_auc']:.3f}"),
            ("Precision", f"{ml['precision'] * 100:.1f}%"),
            ("Recall", f"{ml['recall'] * 100:.1f}%"),
        ]
    )
    event_table = html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("event"),
                        html.Th("instrument"),
                        html.Th("date"),
                        html.Th("return"),
                        html.Th("abs z"),
                        html.Th("vol z"),
                    ]
                )
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(row["event_id"]),
                            html.Td(row["instrument"]),
                            html.Td(row["event_date"]),
                            html.Td(f"{row['event_log_return']:.4f}"),
                            html.Td(f"{row['event_abs_return_zscore']:.3f}"),
                            html.Td(f"{row['event_vol_5d_zscore']:.3f}"),
                        ]
                    )
                    for row in events["rows"]
                ]
            ),
        ]
    )

    return [
        ("ml validation", _ml_validation_panel(ml)),
        ("backtest report", _backtest_report_panel(backtest)),
        ("real fx calibration", _real_fx_panel(real_fx)),
        (
            "option-pricing ml",
            html.Section(
                [
                    html.H2("Option Pricing Via Machine Learning"),
                    ml_metrics,
                    html.Div(
                        [
                            dcc.Graph(figure=build_surface_heatmap_figure(option_ml), config={"displayModeBar": True}),
                            dcc.Graph(figure=build_prediction_scatter_figure(option_ml), config={"displayModeBar": True}),
                            dcc.Graph(figure=build_residual_figure(option_ml), config={"displayModeBar": True}),
                        ],
                        className="triple-grid",
                    ),
                ],
                id="option-pricing-ml-panel",
                className="panel full",
            ),
        ),
        (
            "event study",
            html.Section([html.H2("World Cup FX Event Stress Test"), event_table], id="event-study-panel", className="panel full"),
        ),
    ]


def _processing_panel() -> html.Section:
    return html.Section(
        [
            html.H2("Processing Data"),
            html.Div("Running pricing, volatility smile, order book, ML, regime, and event-study pipeline.", className="muted"),
            dcc.Loading(html.Div(id="loading-target"), type="circle", color="#43c6db"),
        ],
        className="panel full",
    )


def _visual_command_strip() -> html.Nav:
    modules = [
        ("3D Fills", "#live-fill-panel"),
        ("Data", "#market-data-tables-panel"),
        ("ML", "#ml-validation-panel"),
        ("Backtest", "#backtest-report-panel"),
        ("Real FX", "#real-fx-panel"),
        ("Option ML", "#option-pricing-ml-panel"),
        ("Event Study", "#event-study-panel"),
        ("Momentum", "#live-regime-surface-panel"),
        ("Volume", "#live-regime-volume-3d"),
    ]
    return html.Nav([html.A(label, href=target, className="visual-link") for label, target in modules], className="visual-strip")


def _dashboard_title_band() -> html.Div:
    return html.Div(
        [
            html.H2("Live Dashboard"),
            html.Div("This is the active terminal: live fills, ML validation, real FX calibration, event stress, and quote-regime sheets.", className="muted"),
        ],
        id="live-dashboard-start",
        className="dashboard-title-band",
    )


def create_live_dashboard(project_root: str | Path = ".") -> Dash:
    root = Path(project_root)
    initial_live_state = initialize_live_sim_state(17.50, 17.65, 11.5, 30.0, 0.0, 0.35)
    app = Dash(__name__, title="FX Options Live Research Dashboard")
    app.layout = html.Div(
        [
            dcc.Interval(id="load-trigger", interval=250, n_intervals=0, max_intervals=1),
            dcc.Interval(id="stage-clock", interval=600, n_intervals=0, max_intervals=8),
            dcc.Interval(id="live-sim-clock", interval=650, n_intervals=0, disabled=False),
            dcc.Store(id="dashboard-data"),
            dcc.Store(id="live-sim-state", data=initial_live_state),
            html.Header(
                [
                    html.Div(
                        [
                            html.H1("FX Options Market-Making Research Terminal"),
                            html.Div("live pipeline: fair value -> smile -> book -> ML -> PnL -> event stress", className="subtitle"),
                        ]
                    ),
                    html.Div([html.Span(className="pulse"), html.Span(id="status-text", children="waiting for pipeline")], className="status"),
                ]
            ),
            html.Div([html.Span("processing data"), html.Div(html.Div(id="progress-bar", className="build-bar"), className="build-track")], className="build-strip"),
            html.Div(id="live-feed-strip-container", children=_live_feed_strip(initial_live_state)),
            _visual_command_strip(),
            _dashboard_title_band(),
            _live_fill_panel(initial_live_state),
            _market_data_tables_panel(initial_live_state),
            html.Main(id="dashboard-main", className="grid", children=[_processing_panel()]),
            _live_regime_surface_panel(initial_live_state),
            _control_panel(),
            html.Div(
                [
                    html.Div(id="live-sim-metrics"),
                    dcc.Graph(id="live-sim-pnl"),
                    dcc.Graph(id="live-sim-inventory"),
                    dcc.Graph(id="live-sim-book"),
                    html.Div(id="live-book-ladder"),
                    html.Div(id="live-sim-tape"),
                    html.Div(id="paper-deploy-metrics"),
                    html.Div(id="paper-live-orders"),
                    html.Div(id="paper-audit-tape"),
                ],
                style={"display": "none"},
            ),
        ],
        className="shell",
    )

    app.index_string = """
    <!doctype html>
    <html>
      <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
          :root { --bg:#080b0f; --panel:#101820; --panel-2:#0d1319; --grid:#22313d; --text:#dce5e8; --muted:#7f919a; --cyan:#43c6db; --green:#67d17a; --red:#ec7063; --amber:#d8a24a; --line:#314451; }
          * { box-sizing: border-box; }
          html { scroll-behavior:smooth; }
          body { margin:0; background:linear-gradient(180deg,#06090c 0%,#080b0f 42%,#0b0d10 100%); color:var(--text); font-family:Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; letter-spacing:0; }
          .shell { min-height:100vh; padding:18px; }
          header { display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid var(--line); padding-bottom:14px; margin-bottom:14px; gap:14px; min-width:0; }
          h1 { margin:0; font-size:24px; line-height:1.15; overflow-wrap:anywhere; }
          h2 { margin:0 0 10px; font-size:13px; line-height:1.25; text-transform:uppercase; overflow-wrap:anywhere; }
          .subtitle, .muted { color:var(--muted); font-size:12px; line-height:1.45; overflow-wrap:anywhere; }
          .status { display:flex; gap:10px; align-items:center; color:var(--muted); font-size:12px; }
          .pulse { width:8px; height:8px; background:var(--green); border-radius:50%; box-shadow:0 0 16px var(--green); animation:pulse 800ms alternate infinite; }
          .build-strip { display:grid; grid-template-columns:160px 1fr; gap:10px; align-items:center; margin-bottom:12px; color:var(--muted); font-size:11px; text-transform:uppercase; }
          .build-track { height:8px; background:#071016; border:1px solid var(--grid); border-radius:999px; overflow:hidden; }
          .build-bar { width:0%; height:100%; background:linear-gradient(90deg,var(--cyan),var(--green),var(--amber)); transition:width 360ms ease; }
          #live-feed-strip-container { position:sticky; top:0; z-index:20; margin-bottom:12px; border:1px solid #2f4655; background:rgba(7,12,16,.94); backdrop-filter:blur(10px); border-radius:6px; box-shadow:0 14px 34px rgba(0,0,0,.34); }
          .live-feed-strip { display:grid; grid-template-columns:repeat(8,minmax(0,1fr)); gap:0; }
          .feed-tile { min-width:0; border-right:1px solid var(--grid); padding:9px 10px; overflow:hidden; }
          .feed-tile:last-child { border-right:0; }
          .feed-tile span { display:block; color:var(--muted); font-size:10px; text-transform:uppercase; margin-bottom:4px; }
          .feed-tile strong { display:block; color:var(--text); font-size:13px; line-height:1.25; font-variant-numeric:tabular-nums; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
          .visual-strip { display:grid; grid-template-columns:repeat(7,minmax(0,1fr)); gap:8px; margin:0 0 12px; }
          .visual-link { color:var(--text); text-decoration:none; text-align:center; background:#0d1319; border:1px solid var(--grid); border-radius:4px; padding:8px 6px; font-size:10px; line-height:1.25; text-transform:uppercase; transition:border-color 180ms ease, background 180ms ease, transform 180ms ease; overflow-wrap:anywhere; }
          .visual-link:hover { background:#111c23; border-color:var(--cyan); transform:translateY(-1px); }
          .grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
          .panel { min-width:0; background:linear-gradient(180deg,#111b23 0%,#0f171e 100%); border:1px solid var(--line); border-radius:6px; padding:12px; box-shadow:0 18px 42px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.025); animation:rise 520ms ease both; }
          .panel:hover { border-color:#3c5564; }
          .full { grid-column:1 / -1; }
          .metric-grid { display:grid; grid-template-columns:repeat(6,minmax(96px,1fr)); gap:8px; }
          .metric { min-width:0; background:#0c1319; border:1px solid var(--grid); border-radius:4px; padding:9px; overflow:hidden; }
          .metric span { display:block; color:var(--muted); font-size:10px; line-height:1.2; margin-bottom:5px; overflow-wrap:anywhere; }
          .metric strong { display:block; font-size:16px; line-height:1.2; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
          .metric-spacer { margin-top:10px; }
          .triple-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin-top:12px; }
          .featured-graph-grid { display:grid; grid-template-columns:minmax(0,1.3fr) minmax(0,1fr); gap:12px; margin-top:12px; }
          .featured-graph-grid .dash-graph:first-child { grid-row:span 2; }
          .quad-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin-top:12px; }
          .double-grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:12px; }
          .controls-panel { margin-bottom:12px; }
          .control-grid { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:10px; margin-bottom:12px; }
          .control-card { background:var(--panel-2); border:1px solid var(--grid); border-radius:4px; padding:10px 10px 4px; min-width:0; overflow:hidden; }
          .control-head { display:flex; justify-content:space-between; gap:8px; align-items:center; margin-bottom:6px; }
          .control-head span { color:var(--muted); font-size:11px; text-transform:uppercase; }
          .control-head strong { font-size:13px; font-variant-numeric:tabular-nums; white-space:nowrap; }
          .control-results { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:12px; }
          .control-graphs { display:grid; grid-template-columns:1fr; gap:12px; }
          .panel-title-row { display:flex; align-items:center; justify-content:space-between; gap:12px; }
          .small-button { background:var(--panel-2); color:var(--text); border:1px solid var(--grid); border-radius:4px; padding:7px 10px; cursor:pointer; }
          .small-button:hover { border-color:var(--cyan); }
          .nested { animation:none; }
          .dash-graph { animation:graphReveal 680ms ease both; }
          .rc-slider-track { background-color:var(--cyan); }
          .rc-slider-handle { border-color:var(--cyan); background-color:#dce5e8; }
          table { width:100%; border-collapse:collapse; font-size:12px; }
          th, td { text-align:right; border-bottom:1px solid var(--grid); padding:7px 6px; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
          th:first-child, td:first-child { text-align:left; }
          th { color:var(--muted); }
          .book-ladder th, .book-ladder td { text-align:right; }
          .book-bid { color:var(--green); background:rgba(103,209,122,.045); }
          .book-ask { color:var(--red); background:rgba(236,112,99,.045); }
          @keyframes rise { from { opacity:0; transform:translateY(10px); filter:saturate(.7); } to { opacity:1; transform:translateY(0); filter:saturate(1); } }
          @keyframes graphReveal { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
          @keyframes pulse { from { box-shadow:0 0 8px var(--green); } to { box-shadow:0 0 24px var(--green); } }
          @media (max-width:1300px) { .triple-grid { grid-template-columns:1fr; } .featured-graph-grid { grid-template-columns:1fr; } .featured-graph-grid .dash-graph:first-child { grid-row:auto; } }
          @media (max-width:1100px) { .grid, .quad-grid, .double-grid, .control-results, .control-graphs { grid-template-columns:1fr; } .metric-grid, .control-grid, .visual-strip, .live-feed-strip { grid-template-columns:repeat(2,minmax(0,1fr)); } header { align-items:flex-start; flex-direction:column; } .feed-tile { border-bottom:1px solid var(--grid); } }
          @media (max-width:720px) { .metric-grid, .control-grid, .visual-strip, .live-feed-strip { grid-template-columns:1fr; } }
        </style>
      </head>
      <body>
        {%app_entry%}
        <footer>{%config%}{%scripts%}{%renderer%}</footer>
      </body>
    </html>
    """

    @app.callback(Output("dashboard-data", "data"), Input("load-trigger", "n_intervals"))
    def load_data(_: int) -> dict:
        return build_dashboard_data(root)

    @app.callback(
        Output("dashboard-main", "children"),
        Output("status-text", "children"),
        Output("progress-bar", "style"),
        Input("dashboard-data", "data"),
        Input("stage-clock", "n_intervals"),
        State("dashboard-main", "children"),
    )
    def render_stages(data: dict | None, tick: int, _current_children: list | None) -> tuple[list, str, dict]:
        if data is None:
            return [_processing_panel()], "processing data: running local quant pipeline", {"width": "4%"}
        if "fill_cloud" not in data or "real_fx" not in data or "confusion_matrix" not in data.get("ml", {}):
            data = build_dashboard_data(root)

        stages = _stage_components(data)
        visible_count = min(len(stages), max(5, tick + 5))
        visible = [component for _, component in stages[:visible_count]]
        stage_name = stages[visible_count - 1][0]
        progress = round(100 * visible_count / len(stages))
        status = "research dashboard live" if visible_count == len(stages) else f"building {stage_name}"
        return visible, status, {"width": f"{progress}%"}

    @app.callback(
        Output("control-pricing-metrics", "children"),
        Output("control-quote-metrics", "children"),
        Output("control-status", "children"),
        Output("spot-control-readout", "children"),
        Output("strike-control-readout", "children"),
        Output("vol-control-readout", "children"),
        Output("expiry-control-readout", "children"),
        Output("inventory-control-readout", "children"),
        Output("toxic-threshold-control-readout", "children"),
        Input("spot-control", "value"),
        Input("strike-control", "value"),
        Input("vol-control", "value"),
        Input("expiry-control", "value"),
        Input("inventory-control", "value"),
        Input("toxic-threshold-control", "value"),
    )
    def update_controls(
        spot: float,
        strike: float,
        volatility_pct: float,
        expiry_days: float,
        inventory: float,
        toxic_threshold: float,
    ) -> tuple[
        Any,
        Any,
        str,
        str,
        str,
        str,
        str,
        str,
        str,
    ]:
        snapshot = build_control_snapshot(spot, strike, volatility_pct, expiry_days, inventory, toxic_threshold)
        status = (
            f"GK fair value {snapshot['price']:.4f}; quote {snapshot['quote_bid']:.4f} / "
            f"{snapshot['quote_ask']:.4f}; toxic-flow proxy {snapshot['toxic_probability'] * 100:.1f}% -> {snapshot['action']}."
        )
        return (
            _control_metric_block(snapshot),
            _quote_metric_block(snapshot),
            status,
            f"{spot:.2f}",
            f"{strike:.2f}",
            f"{volatility_pct:.1f}%",
            f"{expiry_days:.0f}d",
            f"{inventory:.0f}",
            f"{toxic_threshold:.2f}",
        )

    @app.callback(
        Output("option-pricing-table", "children"),
        Input("spot-control", "value"),
        Input("strike-control", "value"),
        Input("vol-control", "value"),
        Input("expiry-control", "value"),
        Input("inventory-control", "value"),
        Input("toxic-threshold-control", "value"),
    )
    def update_option_pricing_table(
        spot: float,
        strike: float,
        volatility_pct: float,
        expiry_days: float,
        inventory: float,
        toxic_threshold: float,
    ) -> html.Table:
        snapshot = build_control_snapshot(spot, strike, volatility_pct, expiry_days, inventory, toxic_threshold)
        return _option_pricing_table(snapshot)

    @app.callback(
        Output("live-sim-state", "data"),
        Output("live-feed-strip-container", "children"),
        Output("live-sim-metrics", "children"),
        Output("live-sim-pnl", "figure"),
        Output("live-sim-inventory", "figure"),
        Output("live-sim-book", "figure"),
        Output("live-book-ladder", "children"),
        Output("live-sim-tape", "children"),
        Output("paper-deploy-metrics", "children"),
        Output("paper-live-orders", "children"),
        Output("paper-audit-tape", "children"),
        Input("live-sim-clock", "n_intervals"),
        Input("live-sim-reset", "n_clicks"),
        Input("spot-control", "value"),
        Input("strike-control", "value"),
        Input("vol-control", "value"),
        Input("expiry-control", "value"),
        Input("inventory-control", "value"),
        Input("toxic-threshold-control", "value"),
        State("live-sim-state", "data"),
    )
    def update_live_sim(
        _tick: int,
        reset_clicks: int,
        spot: float,
        strike: float,
        volatility_pct: float,
        expiry_days: float,
        inventory: float,
        toxic_threshold: float,
        state: dict | None,
    ) -> tuple[dict, Any, Any, go.Figure, go.Figure, go.Figure, Any, Any, Any, Any, Any]:
        config = _live_sim_config(spot, strike, volatility_pct, expiry_days, inventory, toxic_threshold)
        if state is None or state.get("config") != config or int(state.get("reset_clicks", 0)) != int(reset_clicks or 0):
            state = initialize_live_sim_state(spot, strike, volatility_pct, expiry_days, inventory, toxic_threshold, reset_clicks or 0)
        for _ in range(3):
            state = advance_live_sim_state(state)
        return (
            state,
            _live_feed_strip(state),
            _live_sim_metrics(state),
            build_live_sim_pnl_figure(state),
            build_live_sim_inventory_figure(state),
            build_live_sim_order_book_figure(state),
            _live_book_ladder(state),
            _live_sim_tape(state),
            _paper_deployment_metrics(state),
            _paper_order_table(state),
            _paper_audit_tape(state),
        )

    @app.callback(
        Output("live-fill-metrics", "children"),
        Output("live-fill-cloud-3d", "figure"),
        Output("live-regime-momentum-3d", "figure"),
        Output("live-regime-volume-3d", "figure"),
        Input("live-sim-state", "data"),
    )
    def update_live_visuals(state: dict | None) -> tuple[Any, go.Figure, go.Figure, go.Figure]:
        if state is None:
            state = initial_live_state
        return (
            _live_fill_metric_block(state),
            build_live_fill_cloud_figure(state),
            build_live_quote_regime_momentum_figure(state),
            build_live_quote_regime_volume_figure(state),
        )

    @app.callback(Output("live-bid-ask-history", "children"), Input("live-sim-state", "data"))
    def update_bid_ask_history(state: dict | None) -> html.Table:
        if state is None:
            state = initial_live_state
        return _bid_ask_history_table(state)

    return app


def run_live_dashboard(project_root: str | Path = ".", host: str = "127.0.0.1", port: int = 8050, debug: bool = False) -> None:
    app = create_live_dashboard(project_root)
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    run_live_dashboard(PROJECT_ROOT, host="127.0.0.1", port=8050, debug=False)
