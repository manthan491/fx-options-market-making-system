# Phase 2: Market Making

Market making starts with a quote:

```text
bid = price where we are willing to buy
ask = price where we are willing to sell
```

The first quote engine uses:

```text
fair_value
base_half_spread
volatility
inventory
```

## Volatility Adjustment

When volatility is higher, quotes should be wider.

Simple formula:

```text
half_spread = base_half_spread + volatility * volatility_spread_multiplier
```

If the market is calm, we quote tighter.

If the market is unstable, we quote wider.

## Inventory Adjustment

If we are long inventory, we do not want to buy more.

So we shift quotes down:

```text
inventory_adjustment = inventory * inventory_skew
mid = fair_value - inventory_adjustment
```

Long inventory:

```text
inventory > 0 -> mid shifts down
```

Short inventory:

```text
inventory < 0 -> mid shifts up
```

## Quote Formula

```text
bid = mid - half_spread
ask = mid + half_spread
```

This is not yet full Avellaneda-Stoikov. It is the first controlled quote engine that lets us understand spread widening and inventory skew before adding a limit order book.

## Fair Value Guardrails

The quote engine is only useful if fair value is trustworthy.

Bad fair value creates bad quotes.

Example:

```text
true value = 105
our fair value = 100
quote = 99 / 101
```

In this case, someone can buy from us at `101` when the option is worth closer to `105`.

That is adverse selection.

So before quoting, we check:

```text
fair value versus observable market mid
market spread width
market data staleness
```

Bad inputs raise errors:

```text
negative price
NaN / infinity
crossed market
invalid guardrail limits
```

Risky but valid market conditions return issues:

```text
fair_value_far_from_market_mid
market_spread_too_wide
market_data_stale
market_data_timestamp_in_future
```

This is important for the final dashboard. Instead of crashing, the system can show:

```text
NOT QUOTING: market_data_stale
```

## Inventory And PnL Accounting

After we quote, trades can happen.

If someone sells to our bid, we buy:

```text
position increases
cash decreases
```

If someone buys from our ask, we sell:

```text
position decreases
cash increases
```

Accounting convention:

```text
buy  quantity at price P -> cash -= P * quantity
sell quantity at price P -> cash += P * quantity
```

Mark-to-market PnL:

```text
pnl = cash + position * fair_value
```

Example:

```text
buy 10 at 99
sell 10 at 101
cash = -990 + 1010 = 20
position = 0
pnl = 20
```

That is spread capture.

If we buy 10 at 99 and fair value is now 100:

```text
cash = -990
position = 10
pnl = -990 + 10 * 100 = 10
```

The position is still open, so this is mark-to-market PnL, not final realized PnL.

## One-Step Market-Maker Simulation

The one-step simulator combines:

```text
fair value guardrails
quote generation
fills
inventory update
mark-to-market PnL
```

Flow:

```text
1. Check fair value snapshot.
2. If clean, create bid/ask quote.
3. Apply any fills.
4. Mark inventory to fair value.
5. Return quote, state, PnL, and any fair-value issues.
```

If fair value is stale or far from market mid, the simulator does not quote:

```text
quote = None
issues = ("market_data_stale",)
```

This is still not the limit order book.

The simulator currently assumes fills are given to it. In the next phase, the limit order book will decide whether our bid or ask actually gets filled under price-time priority.
