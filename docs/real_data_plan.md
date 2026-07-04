# Real Data Plan

Synthetic data is useful for building the engine, but the final project must separate real observations from simulated components.

## Data Tracks

### Track A: Real Spot FX And Event Data

This track is realistic and free.

Primary instruments:

- USD/MXN
- USD/CAD

Official source:

- FRED `DEXMXUS`: Mexican pesos to one U.S. dollar, daily.
- FRED `DEXCAUS`: Canadian dollars to one U.S. dollar, daily.

Local download command:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/download_fred_fx.py
```

Saved files:

```text
data/raw/fred/DEXMXUS.csv
data/raw/fred/DEXCAUS.csv
```

Processed feature command:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/build_fx_features.py
```

Processed files:

```text
data/processed/fx/DEXMXUS_features.csv
data/processed/fx/DEXCAUS_features.csv
```

Current standard features:

```text
log_return
realized_vol_5d
realized_vol_20d
```

## Why Returns And Realized Volatility

Raw FX levels are not enough for stress testing.

Example:

```text
USD/MXN = 17.44
```

That tells us the exchange rate, but not whether the day was calm or stressful.

So we convert prices into log returns:

```text
log_return = log(today_price / yesterday_price)
```

Then we compute rolling realized volatility:

```text
realized_vol = standard_deviation(recent_returns) * sqrt(252)
```

This lets us compare World Cup event windows against normal market behavior.

Use cases:

- World Cup 2026 event windows.
- Spot return and realized volatility analysis.
- Stress-day versus normal-day comparison.

### Track B: Real Option Volatility Data

This is the hard part.

FX option volatility quotes such as:

- ATM volatility
- 25D risk reversal
- 25D butterfly

are usually OTC dealer/broker data and often require paid sources such as Bloomberg, Refinitiv, ICE, or specialist FX options vendors.

For the project, we handle this honestly:

1. Use sample quotes while building the pricer, smile, and surface engine.
2. Add a loader format that can ingest real ATM/RR/BF quotes if we obtain them.
3. For final stress testing, use real spot FX data immediately and clearly label any option-vol data as either real, live-collected, or proxy.

### Track C: Exchange/ETF Option Proxies

If OTC FX option history is unavailable, use listed proxies:

- EWW for Mexico equity exposure.
- EWC for Canada equity exposure.
- Option chains if available through a broker/data vendor.

This is not the same as USD/MXN or USD/CAD OTC FX options, so the paper must label it as a proxy.

## Research Standard

The final paper must not hide data limitations.

Acceptable framing:

```text
We use real spot FX data for event stress windows and evaluate how the market-making engine would alter quotes and risk controls under those observed moves. Option volatility surfaces are built from real quotes where available and otherwise from clearly labeled sample/proxy quotes.
```

Unacceptable framing:

```text
We proved World Cup outcomes move FX options markets.
```

The goal is honest research, not overclaiming.
