# Phase 3: Market Microstructure

The first microstructure component is a limit order book.

The core rule is price-time priority:

```text
1. Better price gets priority.
2. If price is the same, older order gets priority.
```

For bids:

```text
higher bid fills first
```

For asks:

```text
lower ask fills first
```

At the same price:

```text
earlier timestamp fills first
```

## Why This Matters

A naive simulator says:

```text
price touched my quote -> I got filled
```

A better simulator asks:

```text
how much queue was ahead of me?
was there enough market order flow to reach my order?
```

This is crucial for market making.

## Live PnL Requirement

The final dashboard must show live or simulated-live PnL.

So every microstructure fill will eventually feed:

```text
fill -> inventory state -> mark-to-market PnL -> dashboard
```

The dashboard should show:

```text
position
cash
fair value
mark-to-market PnL
recent fills
quote status
```

## Order Book Visual Requirement

The final dashboard must include an order book visual.

Minimum view:

```text
ask depth ladder
best ask
spread
best bid
bid depth ladder
our bid/ask highlighted
recent trades
```

Example shape:

```text
ASK  101.50 | 30
ASK  101.00 | 10 <- our ask
MID  100.00
BID   99.00 | 10 <- our bid
BID   98.50 | 40
```

This visual matters because price-time priority is hard to understand from PnL alone.

## Market-Maker Fill Integration

The order book now lets us:

```text
1. Add our bid and ask.
2. Execute market flow.
3. Detect fills where resting_owner == our market maker.
4. Convert those trades into inventory fills.
5. Mark live PnL.
```

This creates the first path from microstructure to live PnL:

```text
order book trade -> own fill -> inventory state -> mark-to-market PnL
```

## Dashboard Depth Snapshot

The order book now exposes a dashboard-ready snapshot:

```text
bids
asks
best_bid
best_ask
mid
spread
```

Each depth level contains:

```text
price
quantity
order_count
has_own_order
```

The dashboard should use `has_own_order` to highlight our quote inside the ladder.

Example:

```text
ASK 101.00 | qty 5  | orders 1 | ours yes
BID  99.00 | qty 15 | orders 2 | ours yes
```

This keeps the UI clean because it does not need to know about individual raw orders unless the user opens a detailed view.

## Simple Market-Making Loop

The first complete loop is:

```text
1. Seed background order book liquidity.
2. Generate our inventory-aware quote.
3. Place our bid and ask in the book.
4. Generate market order flow.
5. Execute flow through price-time priority.
6. Convert own trades into fills.
7. Update inventory and live mark-to-market PnL.
8. Emit order book depth snapshot for the dashboard.
```

This produces a stream of:

```text
market_order_side
market_order_quantity
own_fills
position
cash
live PnL
depth snapshot
```

That stream is the first backend feed for the future Bloomberg-style dashboard.

## Markout Analysis

Markout asks:

```text
After we got filled, did the market move for us or against us?
```

For a buy fill:

```text
markout_per_unit = future_fair_value - fill_price
```

For a sell fill:

```text
markout_per_unit = fill_price - future_fair_value
```

If markout is negative, the fill moved against us.

Example:

```text
we sell at 101
future fair value = 103
markout = 101 - 103 = -2
```

That is toxic flow.

## When ML Starts

ML starts after markout because supervised ML needs labels.

Our first ML problem will be:

```text
features before/at fill -> toxic or benign fill
```

Example features:

```text
spread
inventory
quote distance from mid
side of market order
recent volatility
book imbalance
```

Label:

```text
is_toxic = markout_per_unit < 0
```

We will begin ML after we can generate a table of simulated fills with features and markout labels.
