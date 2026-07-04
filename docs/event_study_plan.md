# Event Study Plan

The event study asks:

```text
Around a verified World Cup event date, did USD/MXN or USD/CAD behave unusually compared with nearby normal trading days?
```

## Why This Comes After Features

Raw prices are not enough.

We first need:

```text
log_return
realized_vol_5d
realized_vol_20d
```

Then each event can be summarized by:

```text
event-day return
event-day realized volatility
pre-event average absolute return
post-event average absolute return
pre-event average realized volatility
post-event average realized volatility
event absolute-return z-score
event realized-volatility z-score
post-vs-pre volatility change
unusual-return flag
unusual-volatility flag
```

## Trading-Day Rule

Football matches can happen on weekends or holidays.

If the event date is not a trading day, the engine uses the next available trading day.

This is important because FX market data does not always have one row for every calendar day.

## Data Honesty

The template file is:

```text
data/raw/events/world_cup_2026_events_template.csv
```

We do not claim a match/event is real until it is populated from a verified source.

Required event columns:

```text
event_id
event_date
instrument
country
event_type
description
source_url
```

The working event file is:

```text
data/raw/events/world_cup_2026_events.csv
```

Current event rows cover host-country group-stage matches for Mexico and Canada where FX data is already available.

Current source:

```text
SB Nation World Cup 2026 schedule and scores
```

The runnable report is:

```bash
/opt/anaconda3/envs/quant/bin/python scripts/run_world_cup_event_study.py
```

The output CSV is:

```text
data/processed/events/world_cup_2026_fx_event_study.csv
```
