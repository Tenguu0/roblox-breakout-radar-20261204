# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun rank](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tenguu0/roblox-breakout-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tenguu0/roblox-breakout-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox Breakout"**
([bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ·
[leaderboard](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4),
$500 total, top 15 paid).

## What it does

`main.py` (Python 3.13, standard library only, deterministic, no network)
reads one snapshot of Roblox game records and writes a ranked shortlist of
at most 10 game ids: the games under 25,000 total visits most likely to
pass 100,000 visits within the following 30 days.

```sh
python3 main.py examples/input/p01.in /tmp/p01.out
```

## Method

Two logistic models score every eligible game — V2 over 20 features, V3
over 26 (growth slope, level, favourites share, session length, age,
spike shape, and three 30-day visit projections measured against the
visits still needed). The final ranking is the rank-average of both
models' probabilities. V3 winsorizes its heavy-tailed features before
z-scoring. Fitted weights live in `final_weights.json`.

The list length adapts to the week's regime, read off the snapshot
itself: quiet weeks list 2, normal weeks 5, viral weeks 10. A week
where nothing breaks out gets an empty list — any pick there scores 0,
an empty list scores 1.

Signals that mattered: log-linear growth slope, favourites/session
conditioning the slope, and one-day spikes that fade within days (a
recent jump, a high max-day share, or a faded launch all count
against a game). Three projections (linear, decaying, exponential)
are scored against the visits still needed to reach 100,000.

## Validation (12 public practice snapshots)

Leave-one-snapshot-out, official checker: mean score **0.609**, **8/12
pass at bar 0.4** (p01 0.000, p02 0.387, p03 0.765, p04 0.360,
p05 0.485, p06 0.393, p07 0.474, p08 0.792, p09 0.646, p10–p12 1.000).
In-sample: mean 0.645, 10/12 pass. The p01 miss is a known noise floor:
its breakouts are a marginal steady grower and a 3-day launch
indistinguishable from a fading spike.

## License

MIT — see `LICENSE`.
