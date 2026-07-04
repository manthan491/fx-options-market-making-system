import json

import pytest

from fxmm.deployment import (
    PaperDeploymentConfig,
    audit_events_to_rows,
    build_paper_deployment_result,
    write_audit_jsonl,
)


def _state_with_rows() -> dict:
    return {
        "position": 4.0,
        "cash": -2.0,
        "fair_value": 0.70,
        "rows": [
            {
                "step": 0,
                "side": "buy",
                "fair_value": 0.70,
                "future_fair_value": 0.72,
                "bid": 0.66,
                "ask": 0.74,
                "fill_price": 0.74,
                "fill_quantity": 3.0,
                "position": -3.0,
                "cash": 2.22,
                "pnl": 0.06,
                "toxic_probability": 0.18,
                "action": "normal quote",
                "spread_multiplier": 1.0,
                "size_multiplier": 1.0,
                "filled": True,
            },
            {
                "step": 1,
                "side": "sell",
                "fair_value": 0.72,
                "future_fair_value": 0.71,
                "bid": 0.68,
                "ask": 0.76,
                "fill_price": 0.68,
                "fill_quantity": 2.0,
                "position": -1.0,
                "cash": 0.86,
                "pnl": 0.15,
                "toxic_probability": 0.22,
                "action": "normal quote",
                "spread_multiplier": 1.0,
                "size_multiplier": 1.0,
                "filled": True,
            },
        ],
    }


def test_paper_deployment_creates_live_orders_and_audit_events() -> None:
    result = build_paper_deployment_result(_state_with_rows(), PaperDeploymentConfig(quote_size=5.0))

    assert result.risk.status == "ACTIVE"
    assert len(result.live_orders) == 2
    assert result.live_orders[0].side == "buy"
    assert result.live_orders[1].side == "sell"
    assert result.fill_count == 2
    assert result.reject_count == 0
    assert result.audit_events[-1].event_type == "risk_check"


def test_paper_deployment_halts_when_position_limit_is_breached() -> None:
    state = _state_with_rows()
    state["rows"][-1]["position"] = 100.0

    result = build_paper_deployment_result(state, PaperDeploymentConfig(max_abs_position=20.0))

    assert result.risk.status == "HALTED"
    assert "position_limit" in result.risk.breaches
    assert result.live_orders == ()


def test_paper_deployment_rejects_invalid_config() -> None:
    with pytest.raises(ValueError, match="quote_size"):
        build_paper_deployment_result(_state_with_rows(), PaperDeploymentConfig(quote_size=0.0))


def test_audit_events_can_be_serialized_to_jsonl(tmp_path) -> None:
    result = build_paper_deployment_result(_state_with_rows())
    rows = audit_events_to_rows(result.audit_events)
    path = write_audit_jsonl(result.audit_events, tmp_path / "audit.jsonl")

    assert rows[0]["event_type"] == "quote_decision"
    loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert loaded[-1]["event_type"] == "risk_check"
