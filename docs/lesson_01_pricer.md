# Lesson 01: The First Fair Value Model

Before we can make markets in FX options, we need a fair value model.

The first model is Garman-Kohlhagen, which is the FX version of Black-Scholes.

The inputs are:

- spot
- strike
- time to expiry
- domestic interest rate
- foreign interest rate
- volatility
- call or put

The outputs are:

- price
- delta
- gamma
- vega
- theta
- vanna
- volga

The most important idea:

```text
pricing model = inputs -> fair value and risk sensitivities
```

## When We Raise An Issue

Greeks are derivatives, so they become unstable when the denominator is too small.

The pricer rejects:

- non-finite values such as NaN or infinity
- non-positive spot or strike
- near-zero time to expiry
- near-zero volatility
- volatility above 5.0, because volatility must be entered as a decimal
- option types other than `call` or `put`

Example:

```text
12% volatility should be entered as 0.12, not 12
```

## Implied Volatility

The pricer answers:

```text
volatility -> option price
```

The implied volatility solver answers the reverse question:

```text
market option price -> volatility
```

We use bisection first because it is robust:

1. Pick a low volatility and high volatility.
2. Price the option at the middle volatility.
3. If the model price is too low, raise the volatility guess.
4. If the model price is too high, lower the volatility guess.
5. Repeat until the price error is tiny.

## FX Delta Quoting

FX option markets often quote volatility by delta, not by strike.

Example:

```text
25-delta call
25-delta put
ATM
```

The first convention we implement is non-premium-adjusted forward delta.

For a call:

```text
forward delta = N(d1)
```

For a put:

```text
forward delta = -N(-d1)
```

A 25-delta call is usually an out-of-the-money call, so its strike is above the forward.

A 25-delta put is usually an out-of-the-money put, so its strike is below the forward.

## ATM, Risk Reversal, Butterfly

FX smile quotes often come as:

```text
ATM vol
25D risk reversal
25D butterfly
```

Definitions:

```text
risk reversal = 25D call vol - 25D put vol
butterfly = average(25D call vol, 25D put vol) - ATM vol
```

So:

```text
25D put vol = ATM + butterfly - risk_reversal / 2
25D call vol = ATM + butterfly + risk_reversal / 2
```

This gives us three smile points:

```text
25D put strike, ATM/forward strike, 25D call strike
```

## What Is A Volatility Smile?

A volatility smile is a table or curve showing how implied volatility changes across strikes for the same expiry.

If all strikes had the same implied volatility, the smile would be flat:

```text
strike 1.05 -> vol 10%
strike 1.10 -> vol 10%
strike 1.15 -> vol 10%
```

In real markets, different strikes often have different implied vols:

```text
strike 1.05 -> vol 11%
strike 1.10 -> vol 10%
strike 1.15 -> vol 12%
```

That shape is the smile or skew.

## What Is A Smile Point?

A smile point is one location on the volatility smile.

It usually contains:

```text
label
strike
implied volatility
option type
delta
```

Example:

```text
25D call point:
strike = 1.18
volatility = 11.5%
option type = call
delta = 25%
```

Our first smile has three points:

```text
25D put point
ATM point
25D call point
```

## What Does 25D Mean?

`25D` means 25-delta.

Delta roughly measures how sensitive the option is to spot.

A 25-delta call is usually an out-of-the-money call with delta around `+0.25`.

A 25-delta put is usually an out-of-the-money put with delta around `-0.25`.

In FX, traders often quote options by delta because it is more stable and trader-friendly than quoting every strike directly.

## What Is A 25D Risk Reversal?

The 25D risk reversal compares call volatility and put volatility:

```text
25D risk reversal = 25D call vol - 25D put vol
```

If risk reversal is positive:

```text
call vol > put vol
```

If risk reversal is negative:

```text
put vol > call vol
```

This tells us which side of the smile is more expensive.

## What Is A 25D Butterfly?

The 25D butterfly tells us how expensive the wings are compared with ATM:

```text
25D butterfly = average(25D call vol, 25D put vol) - ATM vol
```

If butterfly is positive, the wings are more expensive than ATM.

In simple terms:

```text
risk reversal = left wing versus right wing
butterfly = wings versus center
```

These two quotes let us reconstruct the 25D put vol and 25D call vol around the ATM vol.
