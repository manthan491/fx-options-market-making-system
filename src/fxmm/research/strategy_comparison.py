from dataclasses import dataclass
from statistics import mean, pstdev

from fxmm.market_making import Fill, InventoryState, QuoteInputs, make_inventory_volatility_quote, mark_to_market
from fxmm.microstructure import SimulatedRun
from fxmm.microstructure import LimitOrderBook
from fxmm.microstructure import add_market_maker_quote, execute_flow_and_update_market_maker, seed_background_liquidity
from fxmm.microstructure import run_simple_market_making_simulation
from fxmm.ml import FillFeatureRecord, ModelAwareRun, QuoteFeatureContext, ToxicityPolicy
from fxmm.ml import build_fill_dataset, build_quote_feature_row, predict_toxic_probability
from fxmm.ml import quote_decision_from_toxic_probability
from fxmm.ml import run_model_aware_market_making_simulation
from fxmm.research.market_regimes import MarketPathStep, MarketRegime, generate_market_path


@dataclass(frozen=True)
class StrategyMetrics:
    name: str
    steps: int
    quote_count: int
    fill_count: int
    toxic_fill_rate: float | None
    final_position: float
    final_pnl: float
    average_toxic_probability: float | None = None


@dataclass(frozen=True)
class StrategyComparison:
    baseline: StrategyMetrics
    model_aware: StrategyMetrics
    pnl_difference: float
    toxic_rate_difference: float | None


@dataclass(frozen=True)
class SimulationParameters:
    steps: int = 50
    fair_value: float = 100.0
    base_half_spread: float = 0.25
    volatility: float = 0.12
    volatility_spread_multiplier: float = 0.0
    inventory_skew: float = 0.05
    quote_quantity: float = 5.0
    flow_quantity: float = 10.0


@dataclass(frozen=True)
class AggregateStrategyMetrics:
    name: str
    paths: int
    mean_final_pnl: float
    pnl_std: float
    worst_final_pnl: float
    best_final_pnl: float
    positive_pnl_rate: float
    mean_fill_count: float
    mean_quote_count: float
    mean_toxic_fill_rate: float | None
    mean_toxic_probability: float | None


@dataclass(frozen=True)
class StrategySweepSummary:
    path_comparisons: tuple[StrategyComparison, ...]
    baseline: AggregateStrategyMetrics
    model_aware: AggregateStrategyMetrics
    mean_pnl_difference: float
    model_outperformed_rate: float


@dataclass(frozen=True)
class RegimeSweepSummary:
    regime: MarketRegime
    summary: StrategySweepSummary


def summarize_baseline_run(run: SimulatedRun, name: str = "baseline") -> StrategyMetrics:
    fill_count = sum(len(step.book_result.own_fills) for step in run.steps)
    return StrategyMetrics(
        name=name,
        steps=len(run.steps),
        quote_count=len(run.steps),
        fill_count=fill_count,
        toxic_fill_rate=None,
        final_position=run.final_state.position,
        final_pnl=run.final_pnl,
        average_toxic_probability=None,
    )


def summarize_model_aware_run(run: ModelAwareRun, name: str = "model_aware") -> StrategyMetrics:
    quote_count = sum(1 for step in run.steps if step.quote_decision.should_quote)
    fill_count = len(run.fill_records)
    toxic_fill_rate = None if run.fill_dataset.empty else float(run.fill_dataset["is_toxic"].mean())
    average_toxic_probability = sum(step.toxic_probability for step in run.steps) / len(run.steps)

    return StrategyMetrics(
        name=name,
        steps=len(run.steps),
        quote_count=quote_count,
        fill_count=fill_count,
        toxic_fill_rate=toxic_fill_rate,
        final_position=run.final_state.position,
        final_pnl=run.final_pnl,
        average_toxic_probability=average_toxic_probability,
    )


def _toxic_fill_rate(fill_records: list[FillFeatureRecord]) -> float | None:
    if not fill_records:
        return None
    return float(build_fill_dataset(tuple(fill_records))["is_toxic"].mean())


def _record_fill_features(
    own_fills: tuple[Fill, ...],
    fair_value: float,
    future_fair_value: float,
    spread: float,
    inventory: float,
    volatility: float,
    book_imbalance: float,
    market_order_side: str,
    recent_order_flow_imbalance: float,
    same_side_run_length: int,
    recent_fair_value_volatility: float,
) -> list[FillFeatureRecord]:
    return [
        FillFeatureRecord(
            fill=fill,
            fair_value_at_fill=fair_value,
            future_fair_value=future_fair_value,
            spread=spread,
            inventory=inventory,
            volatility=volatility,
            book_imbalance=book_imbalance,
            market_order_side=market_order_side,
            recent_order_flow_imbalance=recent_order_flow_imbalance,
            same_side_run_length=same_side_run_length,
            recent_fair_value_volatility=recent_fair_value_volatility,
        )
        for fill in own_fills
    ]


def _side_value(market_order_side: str) -> float:
    return 1.0 if market_order_side == "buy" else -1.0


def _path_context_features(path: tuple[MarketPathStep, ...], index: int, window: int = 5) -> tuple[float, int, float]:
    recent_steps = path[max(0, index - window + 1) : index + 1]
    recent_order_flow_imbalance = sum(_side_value(step.market_order_side) for step in recent_steps) / len(recent_steps)

    current_side = path[index].market_order_side
    same_side_run_length = 0
    for step in reversed(path[: index + 1]):
        if step.market_order_side != current_side:
            break
        same_side_run_length += 1

    recent_fair_values = [step.fair_value for step in recent_steps]
    if len(recent_fair_values) < 2:
        recent_fair_value_volatility = 0.0
    else:
        moves = [
            abs(current - previous)
            for previous, current in zip(recent_fair_values, recent_fair_values[1:])
        ]
        recent_fair_value_volatility = mean(moves)

    return recent_order_flow_imbalance, same_side_run_length, recent_fair_value_volatility


def summarize_baseline_on_market_path(
    path: tuple[MarketPathStep, ...],
    parameters: SimulationParameters,
    name: str = "baseline",
    owner: str = "mm",
) -> StrategyMetrics:
    if not path:
        raise ValueError("path must not be empty")

    state = InventoryState()
    fill_records: list[FillFeatureRecord] = []

    for index, path_step in enumerate(path):
        recent_order_flow_imbalance, same_side_run_length, recent_fair_value_volatility = _path_context_features(
            path,
            index,
        )
        book = LimitOrderBook()
        seed_background_liquidity(book, fair_value=path_step.fair_value)
        quote = make_inventory_volatility_quote(
            QuoteInputs(
                fair_value=path_step.fair_value,
                base_half_spread=parameters.base_half_spread,
                volatility=parameters.volatility,
                volatility_spread_multiplier=parameters.volatility_spread_multiplier,
                inventory=state.position,
                inventory_skew=parameters.inventory_skew,
            )
        )
        add_market_maker_quote(
            book,
            owner=owner,
            bid=quote.bid,
            ask=quote.ask,
            quantity=parameters.quote_quantity,
            timestamp=100 + path_step.step,
        )
        result = execute_flow_and_update_market_maker(
            book=book,
            market_order_side=path_step.market_order_side,
            market_order_quantity=parameters.flow_quantity,
            market_maker_owner=owner,
            state=state,
            fair_value=path_step.fair_value,
        )
        fill_records.extend(
            _record_fill_features(
                result.own_fills,
                fair_value=path_step.fair_value,
                future_fair_value=path_step.future_fair_value,
                spread=quote.ask - quote.bid,
                inventory=state.position,
                volatility=parameters.volatility,
                book_imbalance=path_step.book_imbalance,
                market_order_side=path_step.market_order_side,
                recent_order_flow_imbalance=recent_order_flow_imbalance,
                same_side_run_length=same_side_run_length,
                recent_fair_value_volatility=recent_fair_value_volatility,
            )
        )
        state = result.state

    final_pnl = mark_to_market(state, path[-1].future_fair_value).mark_to_market_pnl
    return StrategyMetrics(
        name=name,
        steps=len(path),
        quote_count=len(path),
        fill_count=len(fill_records),
        toxic_fill_rate=_toxic_fill_rate(fill_records),
        final_position=state.position,
        final_pnl=final_pnl,
        average_toxic_probability=None,
    )


def summarize_model_aware_on_market_path(
    model,
    path: tuple[MarketPathStep, ...],
    parameters: SimulationParameters,
    toxicity_policy: ToxicityPolicy = ToxicityPolicy(),
    name: str = "model_aware",
    owner: str = "mm",
) -> StrategyMetrics:
    if not path:
        raise ValueError("path must not be empty")

    state = InventoryState()
    fill_records: list[FillFeatureRecord] = []
    toxic_probabilities: list[float] = []
    quote_count = 0

    for index, path_step in enumerate(path):
        recent_order_flow_imbalance, same_side_run_length, recent_fair_value_volatility = _path_context_features(
            path,
            index,
        )
        preliminary_quote = make_inventory_volatility_quote(
            QuoteInputs(
                fair_value=path_step.fair_value,
                base_half_spread=parameters.base_half_spread,
                volatility=parameters.volatility,
                volatility_spread_multiplier=parameters.volatility_spread_multiplier,
                inventory=state.position,
                inventory_skew=parameters.inventory_skew,
            )
        )
        fill_side = "sell" if path_step.market_order_side == "buy" else "buy"
        expected_fill_price = preliminary_quote.ask if fill_side == "sell" else preliminary_quote.bid
        feature_row = build_quote_feature_row(
            QuoteFeatureContext(
                fill_side=fill_side,
                expected_fill_price=expected_fill_price,
                expected_fill_quantity=min(parameters.quote_quantity, parameters.flow_quantity),
                fair_value_at_fill=path_step.fair_value,
                spread=preliminary_quote.ask - preliminary_quote.bid,
                inventory=state.position,
                volatility=parameters.volatility,
                book_imbalance=path_step.book_imbalance,
                market_order_side=path_step.market_order_side,
                recent_order_flow_imbalance=recent_order_flow_imbalance,
                same_side_run_length=same_side_run_length,
                recent_fair_value_volatility=recent_fair_value_volatility,
            )
        )
        toxic_probability = predict_toxic_probability(model, feature_row)
        toxic_probabilities.append(toxic_probability)
        quote_decision = quote_decision_from_toxic_probability(toxic_probability, toxicity_policy)
        if not quote_decision.should_quote:
            continue

        quote_count += 1
        book = LimitOrderBook()
        seed_background_liquidity(book, fair_value=path_step.fair_value)
        final_quote = make_inventory_volatility_quote(
            QuoteInputs(
                fair_value=path_step.fair_value,
                base_half_spread=parameters.base_half_spread * quote_decision.spread_multiplier,
                volatility=parameters.volatility,
                volatility_spread_multiplier=parameters.volatility_spread_multiplier,
                inventory=state.position,
                inventory_skew=parameters.inventory_skew,
            )
        )
        add_market_maker_quote(
            book,
            owner=owner,
            bid=final_quote.bid,
            ask=final_quote.ask,
            quantity=parameters.quote_quantity * quote_decision.size_multiplier,
            timestamp=100 + path_step.step,
        )
        result = execute_flow_and_update_market_maker(
            book=book,
            market_order_side=path_step.market_order_side,
            market_order_quantity=parameters.flow_quantity,
            market_maker_owner=owner,
            state=state,
            fair_value=path_step.fair_value,
        )
        fill_records.extend(
            _record_fill_features(
                result.own_fills,
                fair_value=path_step.fair_value,
                future_fair_value=path_step.future_fair_value,
                spread=final_quote.ask - final_quote.bid,
                inventory=state.position,
                volatility=parameters.volatility,
                book_imbalance=path_step.book_imbalance,
                market_order_side=path_step.market_order_side,
                recent_order_flow_imbalance=recent_order_flow_imbalance,
                same_side_run_length=same_side_run_length,
                recent_fair_value_volatility=recent_fair_value_volatility,
            )
        )
        state = result.state

    final_pnl = mark_to_market(state, path[-1].future_fair_value).mark_to_market_pnl
    return StrategyMetrics(
        name=name,
        steps=len(path),
        quote_count=quote_count,
        fill_count=len(fill_records),
        toxic_fill_rate=_toxic_fill_rate(fill_records),
        final_position=state.position,
        final_pnl=final_pnl,
        average_toxic_probability=mean(toxic_probabilities),
    )


def _mean_optional(values: list[float | None]) -> float | None:
    present_values = [value for value in values if value is not None]
    if not present_values:
        return None
    return mean(present_values)


def aggregate_strategy_metrics(metrics: list[StrategyMetrics], name: str) -> AggregateStrategyMetrics:
    if not metrics:
        raise ValueError("metrics must not be empty")

    pnls = [metric.final_pnl for metric in metrics]
    return AggregateStrategyMetrics(
        name=name,
        paths=len(metrics),
        mean_final_pnl=mean(pnls),
        pnl_std=pstdev(pnls) if len(pnls) > 1 else 0.0,
        worst_final_pnl=min(pnls),
        best_final_pnl=max(pnls),
        positive_pnl_rate=mean([1.0 if pnl > 0 else 0.0 for pnl in pnls]),
        mean_fill_count=mean([metric.fill_count for metric in metrics]),
        mean_quote_count=mean([metric.quote_count for metric in metrics]),
        mean_toxic_fill_rate=_mean_optional([metric.toxic_fill_rate for metric in metrics]),
        mean_toxic_probability=_mean_optional([metric.average_toxic_probability for metric in metrics]),
    )


def compare_strategy_runs(baseline_run: SimulatedRun, model_aware_run: ModelAwareRun) -> StrategyComparison:
    baseline = summarize_baseline_run(baseline_run)
    model_aware = summarize_model_aware_run(model_aware_run)

    toxic_rate_difference = None
    if baseline.toxic_fill_rate is not None and model_aware.toxic_fill_rate is not None:
        toxic_rate_difference = model_aware.toxic_fill_rate - baseline.toxic_fill_rate

    return StrategyComparison(
        baseline=baseline,
        model_aware=model_aware,
        pnl_difference=model_aware.final_pnl - baseline.final_pnl,
        toxic_rate_difference=toxic_rate_difference,
    )


def compare_strategies_on_market_path(
    model,
    path: tuple[MarketPathStep, ...],
    parameters: SimulationParameters,
    toxicity_policy: ToxicityPolicy = ToxicityPolicy(),
) -> StrategyComparison:
    baseline = summarize_baseline_on_market_path(path, parameters)
    model_aware = summarize_model_aware_on_market_path(model, path, parameters, toxicity_policy=toxicity_policy)

    toxic_rate_difference = None
    if baseline.toxic_fill_rate is not None and model_aware.toxic_fill_rate is not None:
        toxic_rate_difference = model_aware.toxic_fill_rate - baseline.toxic_fill_rate

    return StrategyComparison(
        baseline=baseline,
        model_aware=model_aware,
        pnl_difference=model_aware.final_pnl - baseline.final_pnl,
        toxic_rate_difference=toxic_rate_difference,
    )


def run_strategy_comparison_sweep(
    model,
    seeds: range | list[int] | tuple[int, ...],
    parameters: SimulationParameters = SimulationParameters(),
) -> StrategySweepSummary:
    if not seeds:
        raise ValueError("seeds must not be empty")

    comparisons: list[StrategyComparison] = []
    for seed in seeds:
        baseline = run_simple_market_making_simulation(
            steps=parameters.steps,
            fair_value=parameters.fair_value,
            base_half_spread=parameters.base_half_spread,
            volatility=parameters.volatility,
            volatility_spread_multiplier=parameters.volatility_spread_multiplier,
            inventory_skew=parameters.inventory_skew,
            quote_quantity=parameters.quote_quantity,
            flow_quantity=parameters.flow_quantity,
            seed=seed,
        )
        model_aware = run_model_aware_market_making_simulation(
            model=model,
            steps=parameters.steps,
            fair_value=parameters.fair_value,
            base_half_spread=parameters.base_half_spread,
            volatility=parameters.volatility,
            volatility_spread_multiplier=parameters.volatility_spread_multiplier,
            inventory_skew=parameters.inventory_skew,
            quote_quantity=parameters.quote_quantity,
            flow_quantity=parameters.flow_quantity,
            seed=seed,
        )
        comparisons.append(compare_strategy_runs(baseline, model_aware))

    baseline_metrics = [comparison.baseline for comparison in comparisons]
    model_aware_metrics = [comparison.model_aware for comparison in comparisons]
    pnl_differences = [comparison.pnl_difference for comparison in comparisons]

    return StrategySweepSummary(
        path_comparisons=tuple(comparisons),
        baseline=aggregate_strategy_metrics(baseline_metrics, "baseline"),
        model_aware=aggregate_strategy_metrics(model_aware_metrics, "model_aware"),
        mean_pnl_difference=mean(pnl_differences),
        model_outperformed_rate=mean([1.0 if difference > 0 else 0.0 for difference in pnl_differences]),
    )


def run_regime_comparison_sweep(
    model,
    regime: MarketRegime,
    seeds: range | list[int] | tuple[int, ...],
    parameters: SimulationParameters = SimulationParameters(),
    toxicity_policy: ToxicityPolicy = ToxicityPolicy(),
) -> RegimeSweepSummary:
    if not seeds:
        raise ValueError("seeds must not be empty")

    regime_parameters = SimulationParameters(
        steps=parameters.steps,
        fair_value=parameters.fair_value,
        base_half_spread=parameters.base_half_spread,
        volatility=regime.volatility,
        volatility_spread_multiplier=parameters.volatility_spread_multiplier,
        inventory_skew=parameters.inventory_skew,
        quote_quantity=parameters.quote_quantity,
        flow_quantity=parameters.flow_quantity,
    )
    comparisons: list[StrategyComparison] = []
    for seed in seeds:
        path = generate_market_path(
            regime=regime,
            steps=regime_parameters.steps,
            initial_fair_value=regime_parameters.fair_value,
            seed=seed,
        )
        comparisons.append(
            compare_strategies_on_market_path(
                model,
                path,
                regime_parameters,
                toxicity_policy=toxicity_policy,
            )
        )

    baseline_metrics = [comparison.baseline for comparison in comparisons]
    model_aware_metrics = [comparison.model_aware for comparison in comparisons]
    pnl_differences = [comparison.pnl_difference for comparison in comparisons]

    return RegimeSweepSummary(
        regime=regime,
        summary=StrategySweepSummary(
            path_comparisons=tuple(comparisons),
            baseline=aggregate_strategy_metrics(baseline_metrics, "baseline"),
            model_aware=aggregate_strategy_metrics(model_aware_metrics, "model_aware"),
            mean_pnl_difference=mean(pnl_differences),
            model_outperformed_rate=mean([1.0 if difference > 0 else 0.0 for difference in pnl_differences]),
        ),
    )
