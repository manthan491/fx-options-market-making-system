# FX Options Market-Making System: Research Report

## Abstract

This project builds a research-grade FX options market-making simulator and dashboard. It combines a Garman-Kohlhagen FX options pricer, Greeks, FX smile construction, a synthetic limit-order-book simulator, queue-aware fill logic, inventory-aware quoting, an adverse-selection classifier, and event-stress analysis around FIFA World Cup 2026 FX windows.

The objective is not to claim a profitable strategy. The objective is to build a rigorous, explainable system that shows how fair value, microstructure, inventory, and toxic-flow prediction interact in an options market-making workflow.

The main empirical result is that the ML-aware quote policy improves risk-adjusted outcomes versus static and inventory-aware baselines in synthetic toxic-flow regimes. Mean PnL remains negative under the full stress set, which is expected because the experiment deliberately includes adverse-flow and event-shock regimes.

## System Thesis

A market maker does not only need a fair option price. It also needs to decide whether the next fill is likely to be benign or adverse.

The project models this chain:

```text
FX spot and option inputs
-> Garman-Kohlhagen fair value and Greeks
-> FX smile / volatility surface features
-> inventory-aware bid/ask quote
-> queue-aware LOB fill simulation
-> post-fill markout
-> toxic-fill classifier
-> ML-aware quote widening, size reduction, or stop-quoting
-> PnL and risk report
```

## Components

### 1. Option Pricing

The pricing engine uses the Garman-Kohlhagen model for FX options, which extends Black-Scholes by using domestic and foreign interest rates.

Current sample output:

```text
Option price: 0.1690
Delta: 0.4125
Gamma: 0.6729
Vega: 1.9479
Vanna: 0.8455
Volga: 0.9224
```

The system also computes a 25-delta FX smile using ATM volatility, 25-delta risk reversal, and 25-delta butterfly quotes.

### 2. Market Microstructure

The simulator contains:

- Limit order book levels.
- Bid and ask depth.
- Price-time priority.
- Background liquidity.
- Market order flow.
- Market maker quote insertion.
- Fill detection.
- Inventory and cash accounting.

The live engine was upgraded so fills are queue-aware:

```text
incoming flow -> queue ahead -> our quote -> fill
```

Example:

```text
Incoming buy flow: 10
Queue ahead of our ask: 7
Our ask size: 5
Flow reaching us: 3
Our fill: min(3, 5) = 3
```

This avoids the unrealistic assumption that every market order instantly fills the market maker's quote.

### 3. Live Market Regimes

The live dashboard simulates four market states:

```text
normal
volatile
toxic burst
liquidity drought
```

Each regime changes:

- Flow size.
- Toxic probability.
- Spread pressure.
- Visible book depth.
- Queue-ahead behavior.
- Spot shock size.

Stop-quoting is treated as a valid market-making state, not a dashboard failure. Missed toxic flow is displayed as yellow fill-cloud dots.

### 4. Adverse Selection Classifier

The ML classifier predicts whether a fill is likely toxic. The target label comes from post-fill markout.

Feature set:

```text
fill quantity
fair value at fill
spread
inventory
volatility
book imbalance
recent order-flow imbalance
same-side run length
recent fair-value volatility
queue ahead
flow reaching our quote
quoted quantity
missed quantity
queue pressure
fill ratio
quote distance from fair
fill side
market order side
market regime
```

Latest classifier output:

```text
Accuracy: 79.72%
Precision: 76.77%
Recall: 76.28%
ROC-AUC: 0.803
Brier score: 0.164
```

Interpretation:

- Precision says: when the model flags toxic flow, it is correct about 76.77% of the time.
- Recall says: it catches about 76.28% of toxic fills.
- ROC-AUC above 0.80 means the classifier ranks toxic fills meaningfully better than random.
- The Brier score checks probability calibration, not only class accuracy.

### 5. Option Pricing Via Machine Learning

A random forest regressor is trained to approximate Garman-Kohlhagen prices from synthetic option states. This is not used as the production pricer; it is used as a learning and visualization module to show model approximation error.

Latest output:

```text
RMSE: 0.1163
MAE: 0.0762
R2: 0.9947
```

Interpretation:

The model approximates the pricing function well over the sampled region, but the analytical pricer remains the source of truth.

### 6. Strategy Backtest

The backtest compares three policies:

```text
static_spread
inventory_aware
ml_aware
```

The policies are tested across four synthetic regimes:

```text
normal
high_vol
toxic_flow
event_shock
```

Latest aggregate results:

| Strategy | Mean PnL | CVaR20 | Worst PnL | Quote Rate | Fill Rate | Toxic Fill Rate |
|---|---:|---:|---:|---:|---:|---:|
| static_spread | -293.27 | -1448.64 | -2883.05 | 100.0% | 100.0% | 39.62% |
| inventory_aware | -75.29 | -206.09 | -247.76 | 100.0% | 30.08% | 41.13% |
| ml_aware | -34.04 | -125.19 | -167.04 | 72.67% | 31.38% | 40.98% |

The ML-aware strategy has the least negative mean PnL and the best downside tail metric.

Regime breakdown:

| Regime | Static PnL | Inventory PnL | ML PnL | ML - Inventory | ML Outperformed |
|---|---:|---:|---:|---:|---:|
| normal | 27.00 | 10.85 | 16.87 | 6.03 | 100.0% |
| high_vol | -61.46 | -14.08 | 4.16 | 18.24 | 91.7% |
| toxic_flow | -815.84 | -192.96 | -97.96 | 95.00 | 100.0% |
| event_shock | -322.79 | -104.99 | -59.22 | 45.77 | 83.3% |

Interpretation:

The ML-aware strategy does not create free profit. It reduces damage. It quotes less often in regimes where fills are likely to move against the maker.

### 7. Real FX Calibration

The real-data layer uses local FRED-derived spot data for USD/MXN and USD/CAD.

Latest local calibration:

| Instrument | Latest Date | Spot | 5d Realized Vol | 20d Realized Vol | Latest Regime |
|---|---:|---:|---:|---:|---|
| USD/MXN | 2026-06-26 | 17.4460 | 11.80% | 9.33% | normal |
| USD/CAD | 2026-06-26 | 1.4182 | 3.94% | 4.58% | normal |

### 8. World Cup Event Stress Test

The World Cup event module tests whether selected event windows create abnormal FX return or volatility behavior.

Latest output:

```text
Event rows: 6
Unusual event flags: 0
```

Interpretation:

The current local event sample does not show unusual FX behavior. That is a valid research result: a high-attention event does not automatically create a tradable FX signal.

## Dashboard Outputs

The live dashboard contains:

- 3D fill data visual.
- Option pricing table.
- Bid/ask history.
- ML explanation and validation.
- Backtest and risk report.
- Real FX calibration.
- Option pricing via ML.
- World Cup FX stress test.
- 3D quote-regime momentum sheet.
- 3D quote-regime volume sheet.
- Live controls for spot, strike, volatility, expiry, inventory, and toxicity threshold.

The first 3D fill visual uses:

- Blue dots for benign fills.
- Red dots for toxic fills.
- Yellow dots for stopped-quote / missed-flow events.

## Verification

Latest full test run:

```text
134 passed
```

Test coverage includes:

- Garman-Kohlhagen pricing.
- Greeks.
- Implied volatility.
- FX smile construction.
- Inventory and PnL accounting.
- Limit order book matching.
- Price-time priority.
- Market maker integration.
- Markout labeling.
- Toxic classifier training and prediction.
- Strategy comparison.
- Dashboard figures and callbacks.
- Paper deployment checks.
- Event-study logic.

## Limitations

This project does not use real historical FX options order-book data. That data is normally paid and institutionally sourced.

The current system uses:

- Real FX spot calibration from local FRED data.
- Synthetic FX option fills and order-book dynamics.
- Synthetic event-stress regimes.
- A research/paper dashboard, not a broker-connected live trading system.

The correct claim is:

```text
This is a tested research simulator for FX options market making and adverse-selection control.
```

The incorrect claim would be:

```text
This is a profitable live trading bot.
```

## Future Work

- Add real historical options chains if a paid data source becomes available.
- Add transaction-cost and latency sensitivity sweeps.
- Add calibrated Hawkes or self-exciting order-flow arrivals.
- Add delta hedging against spot FX.
- Add paper broker integration only after risk controls are hardened.
- Export dashboard screenshots/GIFs for GitHub and LinkedIn.
