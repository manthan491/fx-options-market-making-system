from fxmm.dashboard import build_dashboard_data, render_dashboard_html


def test_build_dashboard_data_has_core_sections() -> None:
    data = build_dashboard_data(".")

    assert "trading" in data
    assert "pricing" in data
    assert "option_ml" in data
    assert "ml" in data
    assert "fill_cloud" in data
    assert "real_fx" in data
    assert "events" in data
    assert "backtest" in data
    assert len(data["trading"]["pnl_path"]) == 30
    assert len(data["pricing"]["smile"]) == 3
    assert data["option_ml"]["r2"] <= 1.0
    assert len(data["option_ml"]["scatter"]) > 0
    assert len(data["option_ml"]["surface"]) > 0
    assert len(data["ml"]["regimes"]) == 4
    assert data["fill_cloud"]["rows"] > 0
    assert len(data["fill_cloud"]["points"]) > 0
    assert len(data["real_fx"]["instruments"]) > 0
    assert len(data["real_fx"]["recent_rows"]) > 0
    assert len(data["ml"]["confusion_matrix"]) == 2
    assert len(data["ml"]["feature_importance"]) > 0
    assert len(data["ml"]["markout_bins"]) > 0
    assert len(data["backtest"]["strategies"]) == 3
    assert len(data["backtest"]["regimes"]) == 4
    assert data["backtest"]["headline"]["best_strategy"] in {"static_spread", "inventory_aware", "ml_aware"}


def test_render_dashboard_html_contains_key_panels() -> None:
    data = {
        "title": "Test Dashboard",
        "trading": {
            "final_pnl": 1.0,
            "final_position": 2.0,
            "final_cash": -3.0,
            "pnl_path": [0.0, 1.0],
            "position_path": [0.0, 2.0],
            "best_bid": 99.5,
            "best_ask": 100.5,
            "spread": 1.0,
            "last_flow_side": "buy",
            "bids": [{"price": 99.5, "quantity": 10.0, "order_count": 1, "has_own_order": True}],
            "asks": [{"price": 100.5, "quantity": 12.0, "order_count": 1, "has_own_order": False}],
        },
        "pricing": {
            "inputs": {
                "spot": 100.0,
                "strike": 101.0,
                "time_to_expiry_days": 30.0,
                "domestic_rate": 0.05,
                "foreign_rate": 0.04,
                "volatility": 0.10,
                "option_type": "call",
            },
            "option_price": 0.1,
            "delta": 0.5,
            "gamma": 0.1,
            "vega": 1.2,
            "theta": -0.1,
            "vanna": 0.2,
            "volga": 0.3,
            "d1": 0.1,
            "d2": 0.0,
            "smile": [
                {"label": "25d_put", "strike": 99.0, "volatility": 0.12, "option_type": "put"},
                {"label": "atm", "strike": 100.0, "volatility": 0.10, "option_type": "atm"},
                {"label": "25d_call", "strike": 101.0, "volatility": 0.11, "option_type": "call"},
            ],
        },
        "ml": {
            "accuracy": 0.7,
            "precision": 0.8,
            "recall": 0.6,
            "roc_auc": 0.75,
            "brier_score": 0.2,
            "thresholds": [
                {
                    "threshold": 0.5,
                    "precision": 0.8,
                    "recall": 0.6,
                    "false_positive_rate": 0.2,
                    "predicted_toxic_rate": 0.4,
                }
            ],
            "regimes": [
                {
                    "name": "normal",
                    "baseline_pnl": 1.0,
                    "model_pnl": 2.0,
                    "pnl_diff": 1.0,
                    "outperformed_rate": 0.5,
                    "model_quotes": 10.0,
                    "model_toxic_probability": 0.2,
                }
            ],
        },
        "option_ml": {
            "rmse": 0.1,
            "mae": 0.05,
            "r2": 0.95,
            "scatter": [{"actual": 1.0, "predicted": 1.1}],
            "residuals": [{"actual": 1.0, "residual": 0.1}],
            "surface": [[{"spot": 100.0, "volatility": 0.2, "price": 1.0}]],
        },
        "events": {
            "unusual_count": 0,
            "rows": [
                {
                    "event_id": "event",
                    "instrument": "DEXMXUS",
                    "event_date": "2026-06-11",
                    "event_log_return": 0.01,
                    "event_abs_return_zscore": 1.0,
                    "event_vol_5d_zscore": 0.5,
                    "is_event_abs_return_unusual": False,
                    "is_event_vol_unusual": False,
                }
            ],
        },
    }

    html = render_dashboard_html(data)

    assert "Live PnL And Inventory" in html
    assert "System Signal Flow" in html
    assert "Option Pricing Steps" in html
    assert "Order Book Visual" in html
    assert "25D FX Smile Visual" in html
    assert "Option Pricing Via Machine Learning Graphs" in html
    assert "3D GK option price surface" in html
    assert "ML predicted price vs GK fair price" in html
    assert "processing data" in html
    assert "research dashboard built from local data" in html
    assert "ML Toxic-Flow Classifier Neuron" in html
    assert "classifier" in html
    assert "World Cup FX Event Study" in html
