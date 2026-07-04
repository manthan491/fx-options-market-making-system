from fxmm.dashboard.live_app import (
    build_order_book_figure,
    build_backtest_regime_figure,
    build_backtest_strategy_figure,
    build_control_snapshot,
    build_control_surface_figure,
    build_confusion_matrix_figure,
    build_fill_cloud_figure,
    build_feature_importance_figure,
    build_live_sim_inventory_figure,
    build_live_sim_order_book_figure,
    build_live_sim_pnl_figure,
    build_live_fill_cloud_figure,
    build_live_quote_regime_momentum_figure,
    build_live_quote_regime_volume_figure,
    build_markout_validation_figure,
    _paper_audit_tape,
    _paper_deployment_metrics,
    _paper_order_table,
    _bid_ask_history_table,
    _live_book_ladder,
    _live_feed_strip,
    _live_sim_tape,
    build_pnl_figure,
    build_prediction_scatter_figure,
    build_price_surface_figure,
    build_quote_regime_fill_figure,
    build_quote_regime_regression_figure,
    build_quote_regime_volume_3d_figure,
    build_quote_control_figure,
    build_real_fx_returns_figure,
    build_real_fx_vol_figure,
    build_residual_figure,
    build_smile_figure,
    build_surface_heatmap_figure,
    build_threshold_tradeoff_figure,
    build_strategy_inventory_figure,
    build_strategy_pnl_figure,
    build_strategy_toxicity_figure,
    create_live_dashboard,
    advance_live_sim_state,
    initialize_live_sim_state,
    run_control_strategy_scenario,
)


def _sample_data() -> dict:
    return {
        "trading": {
            "pnl_path": [0.0, 1.0, 0.5],
            "bids": [{"price": 99.5, "quantity": 10.0}, {"price": 99.0, "quantity": 7.0}],
            "asks": [{"price": 100.5, "quantity": 8.0}, {"price": 101.0, "quantity": 6.0}],
        },
        "pricing": {
            "smile": [
                {"label": "25d_put", "strike": 99.0, "volatility": 0.12},
                {"label": "atm", "strike": 100.0, "volatility": 0.10},
                {"label": "25d_call", "strike": 101.0, "volatility": 0.11},
            ]
        },
        "option_ml": {
            "scatter": [{"actual": 1.0, "predicted": 1.1}, {"actual": 2.0, "predicted": 1.9}],
            "residuals": [{"actual": 1.0, "residual": 0.1}, {"actual": 2.0, "residual": -0.1}],
            "surface": [
                [
                    {"spot": 99.0, "volatility": 0.10, "price": 0.8},
                    {"spot": 100.0, "volatility": 0.10, "price": 1.0},
                ],
                [
                    {"spot": 99.0, "volatility": 0.12, "price": 0.9},
                    {"spot": 100.0, "volatility": 0.12, "price": 1.2},
                ],
            ],
        },
        "fill_cloud": {
            "points": [
                {
                    "spread": 1.0,
                    "inventory": -5.0,
                    "markout_pnl": 0.3,
                    "volatility": 0.1,
                    "book_imbalance": 0.2,
                    "is_toxic": False,
                    "fill_side": "buy",
                },
                {
                    "spread": 2.0,
                    "inventory": 6.0,
                    "markout_pnl": -0.8,
                    "volatility": 0.3,
                    "book_imbalance": -0.7,
                    "is_toxic": True,
                    "fill_side": "sell",
                },
            ],
            "toxic_rate": 0.5,
            "rows": 2,
            "mean_markout_pnl": -0.25,
        },
        "real_fx": {
            "instruments": [
                {
                    "instrument": "USD/MXN",
                    "latest_spot": 17.0,
                    "latest_realized_vol_20d": 0.12,
                    "latest_regime": "normal",
                }
            ],
            "recent_rows": [
                {
                    "date": "2026-06-01",
                    "instrument": "USD/MXN",
                    "spot": 17.0,
                    "log_return": 0.001,
                    "realized_vol_5d": 0.10,
                    "realized_vol_20d": 0.12,
                    "regime": "normal",
                },
                {
                    "date": "2026-06-02",
                    "instrument": "USD/MXN",
                    "spot": 17.1,
                    "log_return": -0.002,
                    "realized_vol_5d": 0.11,
                    "realized_vol_20d": 0.14,
                    "regime": "stress",
                },
            ],
            "events": [{"event_date": "2026-06-02", "instrument": "DEXMXUS"}],
        },
        "ml": {
            "accuracy": 0.8,
            "precision": 0.75,
            "recall": 0.7,
            "roc_auc": 0.85,
            "brier_score": 0.14,
            "confusion_matrix": [[12, 3], [4, 11]],
            "thresholds": [
                {"threshold": 0.2, "precision": 0.6, "recall": 0.9, "false_positive_rate": 0.4, "predicted_toxic_rate": 0.7},
                {"threshold": 0.5, "precision": 0.75, "recall": 0.7, "false_positive_rate": 0.2, "predicted_toxic_rate": 0.5},
            ],
            "feature_importance": [
                {"feature": "book_imbalance", "coefficient": 1.4, "abs_coefficient": 1.4},
                {"feature": "inventory", "coefficient": -0.7, "abs_coefficient": 0.7},
            ],
            "markout_bins": [
                {"bucket": "-1:-0.25", "fills": 8, "toxic_rate": 0.9, "mean_markout_pnl": -3.0},
                {"bucket": "0.25:1", "fills": 10, "toxic_rate": 0.1, "mean_markout_pnl": 2.0},
            ],
        },
        "backtest": {
            "strategies": [
                {
                    "name": "static_spread",
                    "mean_final_pnl": 1.0,
                    "cvar_20": -2.0,
                    "fill_rate": 0.8,
                    "mean_toxic_fill_rate": 0.4,
                },
                {
                    "name": "inventory_aware",
                    "mean_final_pnl": 1.5,
                    "cvar_20": -1.5,
                    "fill_rate": 0.7,
                    "mean_toxic_fill_rate": 0.35,
                },
                {
                    "name": "ml_aware",
                    "mean_final_pnl": 2.1,
                    "cvar_20": -0.8,
                    "fill_rate": 0.55,
                    "mean_toxic_fill_rate": 0.22,
                },
            ],
            "regimes": [
                {"regime": "normal", "static_pnl": 1.0, "inventory_pnl": 1.2, "ml_pnl": 1.4},
                {"regime": "event_shock", "static_pnl": -1.0, "inventory_pnl": -0.4, "ml_pnl": 0.2},
            ],
            "headline": {
                "best_strategy": "ml_aware",
                "best_mean_pnl": 2.1,
                "ml_minus_inventory": 0.6,
                "ml_toxic_rate_change": -0.13,
            },
        },
    }


def test_live_dashboard_plotly_figures_have_expected_traces() -> None:
    data = _sample_data()

    assert build_price_surface_figure(data["option_ml"]).data[0].type == "surface"
    assert build_surface_heatmap_figure(data["option_ml"]).data[0].type == "heatmap"
    assert len(build_prediction_scatter_figure(data["option_ml"]).data) == 2
    assert build_residual_figure(data["option_ml"]).data[0].type == "bar"
    assert build_pnl_figure(data["trading"]).data[0].type == "scatter"
    assert len(build_order_book_figure(data["trading"]).data) == 2
    assert build_smile_figure(data["pricing"]).data[0].type == "scatter"
    assert build_real_fx_vol_figure(data["real_fx"]).data[0].type == "scatter"
    assert build_real_fx_returns_figure(data["real_fx"]).data[0].type == "scatter"
    assert build_fill_cloud_figure(data["fill_cloud"]).data[0].type == "scatter3d"
    assert build_confusion_matrix_figure(data["ml"]).data[0].type == "heatmap"
    assert len(build_threshold_tradeoff_figure(data["ml"]).data) == 4
    assert build_feature_importance_figure(data["ml"]).data[0].type == "bar"
    assert len(build_markout_validation_figure(data["ml"]).data) == 2
    assert build_backtest_strategy_figure(data["backtest"]).data[0].type == "bar"
    assert len(build_backtest_regime_figure(data["backtest"]).data) == 3


def test_create_live_dashboard_has_processing_layout() -> None:
    app = create_live_dashboard(".")

    assert app.title == "FX Options Live Research Dashboard"
    assert app.layout is not None
    assert "dashboard-data.data" in app.callback_map
    assert "..dashboard-main.children...status-text.children...progress-bar.style.." in app.callback_map
    assert "..control-pricing-metrics.children...control-quote-metrics.children...control-status.children...spot-control-readout.children...strike-control-readout.children...vol-control-readout.children...expiry-control-readout.children...inventory-control-readout.children...toxic-threshold-control-readout.children.." in app.callback_map
    assert "option-pricing-table.children" in app.callback_map
    assert "..live-sim-state.data...live-feed-strip-container.children...live-sim-metrics.children...live-sim-pnl.figure...live-sim-inventory.figure...live-sim-book.figure...live-book-ladder.children...live-sim-tape.children...paper-deploy-metrics.children...paper-live-orders.children...paper-audit-tape.children.." in app.callback_map
    assert "..live-fill-metrics.children...live-fill-cloud-3d.figure...live-regime-momentum-3d.figure...live-regime-volume-3d.figure.." in app.callback_map
    assert "live-bid-ask-history.children" in app.callback_map


def test_control_snapshot_updates_pricing_quotes_and_risk() -> None:
    low_risk = build_control_snapshot(17.5, 17.65, 11.5, 30.0, 0.0, 0.50)
    high_risk = build_control_snapshot(17.5, 17.65, 30.0, 30.0, 45.0, 0.30)

    assert low_risk["price"] > 0
    assert low_risk["quote_bid"] < low_risk["quote_ask"]
    assert low_risk["action"] == "quote normally"
    assert high_risk["toxic_probability"] > low_risk["toxic_probability"]
    assert high_risk["action"] in {"widen / reduce size", "stop quoting"}


def test_control_figures_are_plotly_surface_and_bar() -> None:
    snapshot = build_control_snapshot(17.5, 17.65, 11.5, 30.0, 0.0, 0.35)

    assert build_control_surface_figure(17.5, 17.65, 11.5, 30.0).data[0].type == "surface"
    assert build_quote_control_figure(snapshot).data[0].type == "bar"


def test_strategy_scenario_compares_baseline_and_risk_aware_paths() -> None:
    scenario = run_control_strategy_scenario(17.5, 17.65, 24.0, 30.0, 35.0, 0.25, steps=12)

    assert len(scenario["rows"]) == 12
    assert "final_baseline_pnl" in scenario
    assert "final_risk_pnl" in scenario
    assert scenario["mean_toxic_probability"] > 0
    assert build_strategy_pnl_figure(scenario).data[0].type == "scatter"
    assert build_strategy_inventory_figure(scenario).data[0].type == "scatter"
    assert build_strategy_toxicity_figure(scenario).data[0].type == "bar"
    assert build_quote_regime_fill_figure(scenario).data[0].type == "bar"
    assert build_quote_regime_regression_figure(scenario).data[0].type == "scatter"
    assert build_quote_regime_volume_3d_figure(scenario).data[0].type == "surface"


def test_live_simulation_advances_state_and_figures() -> None:
    state = initialize_live_sim_state(17.5, 17.65, 11.5, 30.0, 0.0, 0.35)
    advanced = advance_live_sim_state(state)

    assert len(advanced["rows"]) == 1
    assert advanced["rows"][0]["step"] == 0
    assert "pnl" in advanced["rows"][0]
    assert "spot" in advanced["rows"][0]
    assert "book_bids" in advanced["rows"][0]
    assert "book_asks" in advanced["rows"][0]
    assert "burst_multiplier" in advanced["rows"][0]
    assert "market_regime" in advanced["rows"][0]
    assert "flow_quantity" in advanced["rows"][0]
    assert "missed_quantity" in advanced["rows"][0]
    assert "queue_ahead" in advanced["rows"][0]
    assert "flow_reaching_our_quote" in advanced["rows"][0]
    assert advanced["rows"][0]["fill_quantity"] <= advanced["rows"][0]["flow_reaching_our_quote"]
    assert advanced["rows"][0]["fill_quantity"] <= advanced["rows"][0]["quoted_quantity"]
    assert len(advanced["rows"][0]["book_bids"]) == 5
    assert len(advanced["rows"][0]["book_asks"]) == 5
    assert build_live_sim_pnl_figure(advanced).data[0].type == "scatter"
    assert build_live_sim_inventory_figure(advanced).data[0].type == "scatter"
    assert len(build_live_sim_order_book_figure(advanced).data) == 2
    assert build_live_fill_cloud_figure(advanced).data[0].type == "scatter3d"
    assert build_live_quote_regime_momentum_figure(advanced).data[0].type == "surface"
    assert build_live_quote_regime_volume_figure(advanced).data[0].type == "surface"
    assert _live_feed_strip(advanced) is not None
    assert _live_book_ladder(advanced) is not None
    assert _paper_deployment_metrics(advanced) is not None
    assert _paper_order_table(advanced) is not None
    assert _paper_audit_tape(advanced) is not None


def test_stop_quoting_state_keeps_live_visuals_renderable() -> None:
    state = initialize_live_sim_state(17.5, 17.65, 80.0, 30.0, 80.0, 0.05)
    for _ in range(10):
        state = advance_live_sim_state(state)

    latest = state["rows"][-1]
    assert latest["action"] == "stop quoting"
    assert latest["quoted_quantity"] == 0.0
    assert latest["fill_quantity"] == 0.0
    assert latest["missed_quantity"] > 0.0
    assert latest["queue_consumed"] <= latest["queue_ahead"]
    assert latest["market_regime"] in {"normal", "volatile", "toxic burst", "liquidity drought"}

    fill_cloud = build_live_fill_cloud_figure(state)
    volume_surface = build_live_quote_regime_volume_figure(state)

    assert fill_cloud.data[-1].name == "stopped quote / missed flow"
    assert len(fill_cloud.data[-1].x) > 0
    assert volume_surface.data[0].type == "surface"
    assert build_live_quote_regime_momentum_figure(state).data[0].type == "surface"
    assert build_live_sim_order_book_figure(state).data[0].type == "bar"
    assert _live_feed_strip(state) is not None
    assert _live_book_ladder(state) is not None
    assert _live_sim_tape(state) is not None
    assert _bid_ask_history_table(state) is not None
