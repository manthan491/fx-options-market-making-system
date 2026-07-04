# Phase 4: ML Adverse-Selection Classifier

ML starts with a table.

Each row is one fill.

The model will learn:

```text
features around the fill -> toxic or benign
```

## Label

The first label comes from markout:

```text
is_toxic = 1 if markout_per_unit < 0
is_toxic = 0 otherwise
```

For a sell fill:

```text
markout = fill_price - future_fair_value
```

If future fair value rises after we sold, markout is negative.

That is toxic.

## First Feature Set

The initial dataset contains:

```text
fill_side
fill_price
fill_quantity
fair_value_at_fill
future_fair_value
spread
inventory
volatility
book_imbalance
market_order_side
quote_distance_from_fair
markout_per_unit
markout_pnl
is_toxic
```

## What You Need To Learn First

Before training a model, learn:

```text
features
labels
classification
train/test split
accuracy
precision
recall
confusion matrix
data leakage
ROC-AUC
Brier score
probability thresholds
```

The model comes after this dataset builder.

## First Model: Logistic Regression

Our first model is logistic regression.

It is a classification model.

Question:

```text
Given the fill features, is this fill toxic?
```

The model sees only information available at or before the fill:

```text
fill_side
fill_quantity
fair_value_at_fill
spread
inventory
volatility
book_imbalance
market_order_side
quote_distance_from_fair
```

The model must not train on future information:

```text
future_fair_value
markout_per_unit
markout_pnl
```

Those columns are used to create the label, not to make the prediction.

## Train/Test Split

We split the data:

```text
train set -> model learns
test set  -> model is evaluated on unseen rows
```

If we evaluate on the same data used for training, we can fool ourselves.

## Metrics

Accuracy:

```text
percentage of predictions that were correct
```

Precision:

```text
when the model says toxic, how often is it right?
```

Recall:

```text
out of all truly toxic fills, how many did the model catch?
```

For adverse selection, recall matters because missing toxic fills can be expensive.

ROC-AUC:

```text
how well the model ranks toxic fills above benign fills
```

Brier score:

```text
how wrong the probability estimates are on average
```

Lower Brier score is better.

Threshold metrics:

```text
what happens if we call a fill toxic at 20%, 35%, 50%, 65%, or 80% probability
```

Lower threshold catches more toxic fills but creates more false alarms.

Higher threshold creates fewer false alarms but misses more toxic fills.

## Where ML Is Used In The Code

ML lives in:

```text
src/fxmm/ml/
```

The current ML files are:

```text
fill_dataset.py
simulated_fill_data.py
toxic_classifier.py
```

`fill_dataset.py` builds the supervised-learning table.

`simulated_fill_data.py` creates controlled simulated fills with toxic and benign examples.

`toxic_classifier.py` trains the logistic regression classifier.

## Why We Use ML

The market maker wants to know:

```text
Should I trust this fill, or is it likely toxic?
```

Rules can help, but ML lets the system combine multiple signals:

```text
spread
inventory
volatility
book imbalance
market order side
quote distance from fair
recent order-flow imbalance
same-side run length
recent fair-value volatility
```

and estimate whether a fill is likely to be toxic.

## Sequence Features

The first model used only a snapshot of one fill.

That misses toxic flow.

Toxic flow is often a sequence:

```text
aggressive buy
aggressive buy
aggressive buy
fair value keeps rising
market maker keeps selling too cheaply
```

So we added:

```text
recent_order_flow_imbalance
same_side_run_length
recent_fair_value_volatility
```

These are not future-looking features.

They describe what happened before or at the quote decision.

## How ML Works Here

Pipeline:

```text
simulated fills
-> feature/label dataset
-> train/test split
-> logistic regression
-> accuracy, precision, recall, confusion matrix
```

Demo command:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/train_toxic_classifier_demo.py
```

## Robustness Sweep

A single simulation path is not enough.

One seed can be lucky.

So the project now runs many seeds:

```text
seed 0 -> baseline vs model-aware
seed 1 -> baseline vs model-aware
seed 2 -> baseline vs model-aware
...
```

Then it summarizes:

```text
mean PnL
PnL volatility
worst PnL
best PnL
positive PnL rate
average fills
average quotes
toxic fill rate
average toxic probability
```

This is closer to how a quant researcher thinks.

We are asking:

```text
Did the model help across many possible paths,
or did it only look good once?
```

Run:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/run_strategy_robustness.py
```

## Market Regimes

The stronger version is regime testing.

Instead of one generic market, we test:

```text
normal
high_vol
toxic_flow
event_shock
```

The important research rule:

```text
baseline and model-aware strategy must trade the same market path
```

That means both strategies see the same:

```text
fair value path
market order side
book imbalance
future fair value
```

Only the quoting decision changes.

This is how we avoid fake improvement.

Run:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/run_regime_robustness.py
```

## Realistic Synthetic Data

The first generator was too clean.

That made the classifier look perfect, which is suspicious.

The generator now adds:

```text
overlapping toxic and benign feature ranges
ambiguous fills where features point the wrong way
noise in volatility, spread, and book imbalance
clustered one-sided flow in toxic-flow regimes
```

This forces the model to learn probabilities instead of memorizing obvious rules.

Current regime result:

```text
normal      -> no change, as expected
high_vol    -> smaller loss
toxic_flow  -> smaller loss after sequence features
event_shock -> much smaller loss
```

This is not the final alpha model.

It is the first correct ML training loop.

## Connecting ML To Quoting

The classifier output should not directly place trades.

It gives a risk estimate:

```text
toxic_probability
```

The quote policy converts that probability into a trading decision:

```text
low toxic probability    -> quote normally
medium toxic probability -> widen spread
high toxic probability   -> widen spread and reduce size
very high probability    -> stop quoting
```

This keeps the system explainable.

Example:

```text
toxic_probability = 0.70
decision = widen quote and reduce size
```

This is how ML enters the market-making loop:

```text
features -> classifier -> toxic probability -> quote policy -> spread/size/stop decision
```

## ML-Aware Simulation Loop

The ML-aware loop connects two pieces:

```text
toxic probability policy
loop-generated fill dataset
```

Flow:

```text
1. Estimate toxic probability from microstructure features.
2. Convert probability into quote decision.
3. If probability is too high, do not quote.
4. Otherwise widen spread and/or reduce size.
5. Place quote in the order book.
6. Execute market flow.
7. Convert our fills into dataset rows.
8. Use future fair value to calculate markout labels.
```

This is the first full ML-to-quoting connection.

Important:

```text
The current default toxic-probability estimator is a transparent placeholder.
The trained classifier will replace it once we wire model.predict_proba into the loop.
```

The value is architectural:

```text
probability -> policy -> quote behavior -> fills -> labels -> next model
```

## Trained Model Inference

The classifier is useful only if we can ask:

```text
given this new feature row, what is the probability it is toxic?
```

That is handled by:

```text
predict_toxic_probability(model, feature_row)
```

It uses:

```text
model.predict_proba(...)
```

and returns the probability of class `1`, where:

```text
1 = toxic
0 = benign
```

This will replace the placeholder toxic-probability function inside the simulation loop.

## Model-Aware Market-Making Loop

The trained-model loop now does this before placing a quote:

```text
1. Build a quote-context feature row.
2. Call model.predict_proba through predict_toxic_probability.
3. Convert toxic probability into quote policy.
4. Widen, reduce size, stop quoting, or quote normally.
5. Send the adjusted quote into the order book.
```

The feature row estimates what a fill would look like if current flow hit our quote.

If incoming flow is a market buy:

```text
our fill_side = sell
expected fill price = our ask
```

If incoming flow is a market sell:

```text
our fill_side = buy
expected fill price = our bid
```

This is the first fully trained-model path:

```text
trained classifier -> toxic probability -> quote decision -> order book -> fills -> PnL
```

## Baseline Versus Model-Aware Comparison

We compare:

```text
baseline quote loop
model-aware quote loop
```

Metrics:

```text
quote_count
fill_count
toxic_fill_rate
average_toxic_probability
final_position
final_pnl
```

This comparison is not proof that ML is better.

It is the first measurement layer for the research report.

Demo command:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/compare_baseline_vs_model.py
```
