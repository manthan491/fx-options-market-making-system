# FX Options Market-Making System

Queue-aware FX options market-making research system with Garman-Kohlhagen pricing, Greeks, synthetic limit-order-book simulation, adverse-selection ML, real FX calibration, World Cup event stress testing, and a live Dash research terminal.

This is a research and engineering project, not a claim of guaranteed profitability. The main result is that an ML-aware quote policy reduces downside versus static and inventory-aware baselines in synthetic toxic-flow regimes.

## What It Builds

- FX option fair value using Garman-Kohlhagen.
- Greeks: delta, gamma, vega, theta, vanna, volga.
- 25-delta FX smile from ATM, risk reversal, and butterfly quotes.
- Synthetic limit order book with price-time priority.
- Queue-aware fill simulation: incoming flow first consumes queue ahead, then reaches our quote.
- Inventory-aware quoting and stop-quoting risk state.
- ML adverse-selection classifier trained on markout-labeled fills.
- Backtest report across static, inventory-aware, and ML-aware quote policies.
- Real USD/MXN and USD/CAD calibration using local FRED data.
- FIFA World Cup 2026 FX event-study stress panel.
- Live Dash dashboard with 3D fill visuals, bid/ask history, pricing table, ML validation, and risk report.

## Current Outputs

Latest full local run:

```text
Tests: 134 passed
GK option price: 0.1690
Delta: 0.4125
Gamma: 0.6729
Vega: 1.9479
Vanna: 0.8455
Volga: 0.9224

Toxic classifier:
Accuracy: 79.72%
Precision: 76.77%
Recall: 76.28%
ROC-AUC: 0.803
Brier score: 0.164

Option-pricing ML:
RMSE: 0.1163
MAE: 0.0762
R2: 0.9947

Backtest mean final PnL:
Static spread: -293.27
Inventory-aware: -75.29
ML-aware: -34.04

Backtest CVaR20:
Static spread: -1448.64
Inventory-aware: -206.09
ML-aware: -125.19
```

The synthetic stress test remains negative overall because the regimes intentionally include toxic-flow and event-shock conditions. The ML-aware policy improves the outcome by quoting less aggressively when fills are likely to be adverse.

## Run

Use the project interpreter:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/run_live_dashboard.py
```

Open:

```text
http://127.0.0.1:8050
```

Build the static dashboard snapshot:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/build_dashboard.py
```

Output:

```text
dashboard/fxmm_dashboard.html
```

Run tests:

```bash
/opt/anaconda3/envs/quant/bin/python -m pytest
```

## Research Report

The full research writeup is here:

```text
docs/research_report.md
```

## Repository Map

```text
src/fxmm/pricing/          FX option pricing, Greeks, IV, smile
src/fxmm/microstructure/   Limit order book and matching logic
src/fxmm/market_making/    Quotes, inventory, markout, fair-value guardrails
src/fxmm/ml/               Fill dataset, toxic classifier, model-aware quoting
src/fxmm/research/         Market regimes and strategy comparison
src/fxmm/events/           World Cup event-study tools
src/fxmm/dashboard/        Live Dash terminal and static dashboard renderer
tests/                     Unit and integration tests
docs/                      Research notes and final report
scripts/                   Runnable project entrypoints
```

## Important Limitation

Historical FX options order-book data is not freely available in this project. The order book and options fills are synthetic, while FX spot calibration and event windows use local real-data files. The correct interpretation is a tested market-making research simulator, not a production trading system.
