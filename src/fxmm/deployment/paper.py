from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PaperDeploymentConfig:
    instrument: str = "USD/MXN 30D call"
    quote_size: float = 5.0
    max_abs_position: float = 60.0
    max_drawdown: float = 10.0
    max_notional: float = 300.0
    toxic_halt_probability: float = 0.80
    audit_window: int = 20


@dataclass(frozen=True)
class PaperOrder:
    order_id: str
    step: int
    instrument: str
    side: str
    price: float
    quantity: float
    status: str


@dataclass(frozen=True)
class AuditEvent:
    timestamp: str
    event_type: str
    step: int
    message: str
    fields: dict[str, Any]


@dataclass(frozen=True)
class PaperRiskSnapshot:
    status: str
    position: float
    fair_value: float
    pnl: float
    notional: float
    toxic_probability: float
    breaches: tuple[str, ...]


@dataclass(frozen=True)
class PaperDeploymentResult:
    risk: PaperRiskSnapshot
    live_orders: tuple[PaperOrder, ...]
    audit_events: tuple[AuditEvent, ...]
    fill_count: int
    reject_count: int


def _require_positive(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def validate_paper_config(config: PaperDeploymentConfig) -> None:
    if not config.instrument.strip():
        raise ValueError("instrument cannot be blank")
    _require_positive("quote_size", config.quote_size)
    _require_positive("max_abs_position", config.max_abs_position)
    _require_positive("max_drawdown", config.max_drawdown)
    _require_positive("max_notional", config.max_notional)
    _require_positive("audit_window", float(config.audit_window))
    if not 0.0 < config.toxic_halt_probability <= 1.0:
        raise ValueError("toxic_halt_probability must be in (0, 1]")


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _event(event_type: str, step: int, message: str, fields: dict[str, Any]) -> AuditEvent:
    return AuditEvent(
        timestamp=_utc_timestamp(),
        event_type=event_type,
        step=step,
        message=message,
        fields=fields,
    )


def _latest_live_row(state: dict) -> dict:
    rows = state.get("rows", [])
    if not rows:
        return {
            "step": -1,
            "fair_value": float(state.get("fair_value", 0.0001)),
            "future_fair_value": float(state.get("fair_value", 0.0001)),
            "bid": 0.0,
            "ask": 0.0,
            "fill_quantity": 0.0,
            "position": float(state.get("position", 0.0)),
            "cash": float(state.get("cash", 0.0)),
            "pnl": 0.0,
            "toxic_probability": 0.0,
            "action": "waiting",
            "filled": False,
        }
    return rows[-1]


def _risk_snapshot(row: dict, config: PaperDeploymentConfig) -> PaperRiskSnapshot:
    position = float(row["position"])
    fair_value = float(row.get("future_fair_value", row.get("fair_value", 0.0001)))
    pnl = float(row["pnl"])
    toxic_probability = float(row["toxic_probability"])
    notional = abs(position * fair_value)

    breaches = []
    if abs(position) > config.max_abs_position:
        breaches.append("position_limit")
    if pnl < -config.max_drawdown:
        breaches.append("drawdown_limit")
    if notional > config.max_notional:
        breaches.append("notional_limit")
    if toxic_probability >= config.toxic_halt_probability:
        breaches.append("toxic_flow_halt")

    if breaches:
        status = "HALTED"
    elif row.get("action") in {"widen", "widen / reduce size", "stop quoting"} or toxic_probability >= config.toxic_halt_probability * 0.75:
        status = "WATCH"
    else:
        status = "ACTIVE"

    return PaperRiskSnapshot(
        status=status,
        position=position,
        fair_value=fair_value,
        pnl=pnl,
        notional=notional,
        toxic_probability=toxic_probability,
        breaches=tuple(breaches),
    )


def _orders_from_row(row: dict, config: PaperDeploymentConfig, risk: PaperRiskSnapshot) -> tuple[PaperOrder, ...]:
    step = int(row["step"])
    if step < 0 or risk.status == "HALTED" or row.get("action") == "stop quoting":
        return ()

    bid = float(row["bid"])
    ask = float(row["ask"])
    quantity = max(0.0, min(config.quote_size, float(row.get("fill_quantity", config.quote_size)) or config.quote_size))
    if bid <= 0.0 or ask <= 0.0 or bid >= ask or quantity <= 0.0:
        return ()

    return (
        PaperOrder(f"PAPER-{step:05d}-BID", step, config.instrument, "buy", bid, quantity, "live"),
        PaperOrder(f"PAPER-{step:05d}-ASK", step, config.instrument, "sell", ask, quantity, "live"),
    )


def build_paper_deployment_result(state: dict, config: PaperDeploymentConfig | None = None) -> PaperDeploymentResult:
    config = config or PaperDeploymentConfig()
    validate_paper_config(config)

    rows = list(state.get("rows", []))
    latest = _latest_live_row(state)
    risk = _risk_snapshot(latest, config)
    live_orders = _orders_from_row(latest, config, risk)
    fill_count = sum(1 for row in rows if row.get("filled"))
    reject_count = sum(1 for row in rows if not row.get("filled"))

    audit_events: list[AuditEvent] = []
    for row in rows[-config.audit_window :]:
        step = int(row["step"])
        audit_events.append(
            _event(
                "quote_decision",
                step,
                str(row["action"]),
                {
                    "bid": float(row["bid"]),
                    "ask": float(row["ask"]),
                    "toxic_probability": float(row["toxic_probability"]),
                    "spread_multiplier": float(row["spread_multiplier"]),
                    "size_multiplier": float(row["size_multiplier"]),
                },
            )
        )
        if row.get("filled"):
            audit_events.append(
                _event(
                    "fill",
                    step,
                    f"paper fill on {row['side']} flow",
                    {
                        "flow_side": row["side"],
                        "fill_price": float(row["fill_price"]),
                        "fill_quantity": float(row["fill_quantity"]),
                        "position_after": float(row["position"]),
                        "pnl_after": float(row["pnl"]),
                    },
                )
            )
        else:
            audit_events.append(
                _event(
                    "reject",
                    step,
                    "no fill because quote size was zero or risk action blocked execution",
                    {"flow_side": row["side"], "action": row["action"]},
                )
            )

    audit_events.append(
        _event(
            "risk_check",
            int(latest["step"]),
            risk.status,
            {
                "position": risk.position,
                "pnl": risk.pnl,
                "notional": risk.notional,
                "toxic_probability": risk.toxic_probability,
                "breaches": list(risk.breaches),
            },
        )
    )

    return PaperDeploymentResult(
        risk=risk,
        live_orders=live_orders,
        audit_events=tuple(audit_events),
        fill_count=fill_count,
        reject_count=reject_count,
    )


def audit_events_to_rows(events: tuple[AuditEvent, ...]) -> list[dict[str, Any]]:
    return [asdict(event) for event in events]


def write_audit_jsonl(events: tuple[AuditEvent, ...], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(asdict(event), sort_keys=True) + "\n")
    return output_path
