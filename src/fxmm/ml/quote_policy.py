from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ToxicityPolicy:
    widen_threshold: float = 0.35
    reduce_size_threshold: float = 0.60
    stop_quoting_threshold: float = 0.80
    max_spread_multiplier: float = 3.0
    min_size_multiplier: float = 0.25


@dataclass(frozen=True)
class ToxicityQuoteDecision:
    toxic_probability: float
    should_quote: bool
    spread_multiplier: float
    size_multiplier: float
    reason: str


def validate_toxicity_policy(policy: ToxicityPolicy) -> None:
    fields = {
        "widen_threshold": policy.widen_threshold,
        "reduce_size_threshold": policy.reduce_size_threshold,
        "stop_quoting_threshold": policy.stop_quoting_threshold,
        "max_spread_multiplier": policy.max_spread_multiplier,
        "min_size_multiplier": policy.min_size_multiplier,
    }
    for name, value in fields.items():
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")

    if not 0.0 <= policy.widen_threshold <= 1.0:
        raise ValueError("widen_threshold must be between 0 and 1")
    if not 0.0 <= policy.reduce_size_threshold <= 1.0:
        raise ValueError("reduce_size_threshold must be between 0 and 1")
    if not 0.0 <= policy.stop_quoting_threshold <= 1.0:
        raise ValueError("stop_quoting_threshold must be between 0 and 1")
    if not policy.widen_threshold <= policy.reduce_size_threshold <= policy.stop_quoting_threshold:
        raise ValueError("thresholds must be ordered: widen <= reduce_size <= stop_quoting")
    if policy.max_spread_multiplier < 1.0:
        raise ValueError("max_spread_multiplier must be at least 1")
    if not 0.0 < policy.min_size_multiplier <= 1.0:
        raise ValueError("min_size_multiplier must be between 0 and 1")


def quote_decision_from_toxic_probability(
    toxic_probability: float,
    policy: ToxicityPolicy = ToxicityPolicy(),
) -> ToxicityQuoteDecision:
    """Map toxic-fill probability to quote risk controls."""
    if not isfinite(toxic_probability):
        raise ValueError("toxic_probability must be finite")
    if not 0.0 <= toxic_probability <= 1.0:
        raise ValueError("toxic_probability must be between 0 and 1")
    validate_toxicity_policy(policy)

    if toxic_probability >= policy.stop_quoting_threshold:
        return ToxicityQuoteDecision(
            toxic_probability=toxic_probability,
            should_quote=False,
            spread_multiplier=policy.max_spread_multiplier,
            size_multiplier=0.0,
            reason="stop_quoting_toxic_probability_high",
        )

    spread_multiplier = 1.0
    size_multiplier = 1.0
    reason = "normal_quote"

    if toxic_probability >= policy.widen_threshold:
        risk_ratio = (toxic_probability - policy.widen_threshold) / (
            policy.stop_quoting_threshold - policy.widen_threshold
        )
        spread_multiplier = 1.0 + risk_ratio * (policy.max_spread_multiplier - 1.0)
        reason = "widen_quote_toxic_probability_elevated"

    if toxic_probability >= policy.reduce_size_threshold:
        size_risk_ratio = (toxic_probability - policy.reduce_size_threshold) / (
            policy.stop_quoting_threshold - policy.reduce_size_threshold
        )
        size_multiplier = 1.0 - size_risk_ratio * (1.0 - policy.min_size_multiplier)
        size_multiplier = max(policy.min_size_multiplier, size_multiplier)
        reason = "widen_and_reduce_size_toxic_probability_high"

    return ToxicityQuoteDecision(
        toxic_probability=toxic_probability,
        should_quote=True,
        spread_multiplier=spread_multiplier,
        size_multiplier=size_multiplier,
        reason=reason,
    )

