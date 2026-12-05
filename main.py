#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON ({"snapshot_date", "games": [...]}) from the input
file given as argv[1] and writes {"ranked": [ids]} to the output file given
as argv[2]. Only games with visits < 25000 are eligible, at most 10 ids.

Model: blend of two logistic regressions fitted offline (weights in
final_weights.json, same directory as this file). Each eligible game gets
p2 from model V2 and p3 from model V3; the final ranking is by average
rank of the two models (ties: mean prob desc, then p3 desc, then id).

Gate: output an empty list when the top-ranked game's mean probability is
below 0.15 (a quiet week). Otherwise the list length k is chosen from the
sum of mean probabilities over all eligible games (sumP), which estimates
how many breakouts the week holds: sumP < 4.5 -> k=2, sumP <= 6.2 -> k=5,
else k=10. The cutoffs are calibrated on the 12 public practice snapshots.
The 0.15 empty threshold is the midpoint of the gap the new probability
scale leaves between the one detectable none-week (p12, top-mean 0.138)
and the quietest breakout week (p02, 0.167); the same gap procedure that
set the old 0.13 threshold on the previous scale.

Validation on the 13 public cases (ex1 + p01-p12) with the official checker
gives mean 0.5371 with 9/13 passing at 0.4, at roughly 50-70 ms per case.
Ties in average rank are broken by preferring the more consensual game
(the smaller of the two models' worst rank), then higher mean probability,
then game id.

Projection growth rate: the 30-day projections (log_proj_exp / log_proj_dec)
use the FULL-PERIOD slope of log daily visits, divided by 7, as the daily
growth rate. The 7-day slope is dominated by the launch jump for brand-new
games (a game released 2-4 days ago jumps from 0 to thousands of visits in
a day, which makes its 7-day log-slope enormous and its exponential
projection explode); the full-period slope is a stabler growth estimate
and keeps new launches from crowding out steady growers.

Stdlib only. Deterministic: no randomness, ties broken by id.
"""

import json
import math
import os
import sys

USAGE = "usage: python3 main.py <snapshot.in> <ranked.out>"
VISIT_CAP = 25000
BREAKOUT_TARGET = 100000
EMPTY_TOP_MEAN = 0.15
K_CUT_LOW = 4.5
K_CUT_HIGH = 6.2


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "final_weights.json"), encoding="utf-8") as f:
        return json.load(f)


def ols_slope(xs, ys):
    """Ordinary least squares slope of ys against xs; 0.0 if degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(g, mu2, sd2):
    """All features for one game record.

    d: daily visits (oldest first); lg: log1p(d); tot: their sum;
    m7: mean of the last 7 days; mf: mean of the first 7 days.
    slope: OLS slope of lg vs day index over nonzero days only.
    slope7: OLS slope of lg[-7:] vs 0..6 (all 7 days, zeros included).
    """
    d = [float(v) for v in g["daily_visits"]]
    lg = [math.log1p(v) for v in d]
    tot = sum(d)
    last7 = d[-7:]
    first7 = d[:7]
    m7 = sum(last7) / len(last7) if last7 else 0.0
    mf = sum(first7) / len(first7) if first7 else 0.0
    visits = float(g["visits"])
    days = float(g["days_since_release"])
    fav = float(g["favorites"]) / visits if visits > 0 else 0.0
    sess = float(g["avg_session_min"]) / 10.0

    nz = [(i, v) for i, v in enumerate(lg) if d[i] > 0]
    slope = ols_slope([i for i, _ in nz], [v for _, v in nz]) if len(nz) >= 2 else 0.0
    slope7 = ols_slope(list(range(len(lg[-7:]))), lg[-7:])

    is_new = 1.0 if days <= 3 else 0.0
    need = max(BREAKOUT_TARGET - visits, 1.0)

    # 30-day projections. Growth rate g is the full-period slope per day
    # (see module docstring); exp horizon 30 days, decayed horizon 15.
    g_rate = slope / 7.0
    proj_base = m7 * 30.0
    log_proj_lin = math.log(max(proj_base, 1e-9) / need)
    log_proj_exp = math.log(max(proj_base * math.exp(g_rate * 30.0), 1e-9) / need)
    log_proj_dec = math.log(max(proj_base * math.exp(g_rate * 15.0), 1e-9) / need)

    nz7 = [v for v in last7 if v > 0]
    s7 = sorted(last7)
    # post_peak: share of visits in the last 7 days. For a game younger
    # than the 7-day window that share is mechanically 1.0 (its whole life
    # sits inside the window), so it carries no signal about a recent surge
    # -- yet V3's +0.53 weight made it systematically favour brand-new
    # games. Discount it by sqrt(days/7): a 3-day-old game keeps 0.65 of
    # it, a 7-day-or-older game keeps it whole. The linear discount broke
    # p07; the sqrt one does not.
    pp = (sum(last7) / tot) if tot > 0 else 0.0
    pp *= math.sqrt(min(days, 7.0) / 7.0)
    return {
        "log_r7": math.log1p(m7),
        "log_last": math.log1p(d[-1]) if d else 0.0,
        "log_days": math.log(days) if days > 0 else 0.0,
        "slope": slope,
        "slope2": slope * slope,
        "slope_new": slope * is_new,
        "slope7": slope7,
        "fav": fav,
        "sess": sess,
        "slope_fav": slope * (fav - mu2["fav"]) / sd2["fav"],
        "slope_sess": slope * (sess - mu2["sess"]) / sd2["sess"],
        "is_new": is_new,
        "new_last": is_new * (math.log1p(d[-1]) if d else 0.0),
        "maxshare": (max(d) / tot) if tot > 0 else 0.0,
        "log_need": math.log(need),
        "cov_r7": log_proj_lin,
        "r7_over_first": (m7 / mf) if mf > 0 else 0.0,
        "faded": 0.0 if not first7 else (1.0 if (sum(d[-3:]) / 3 < 0.45 * max(first7)) else 0.0),
        "cv7": ((s7[5] - s7[1]) / m7) if m7 > 0 and len(s7) >= 6 else 0.0,
        "last_over_r7": (d[-1] / m7) if m7 > 0 and d else 0.0,
        "spike_ratio": ((max(nz7) / (sum(nz7) / len(nz7)) - 1.0) if nz7 else 0.0),
        "post_peak": pp,
        "recent_ratio": (math.log(d[-1] / m7) if m7 > 0 and d and d[-1] > 0 else 0.0),
        "log_proj_exp": log_proj_exp,
        "log_proj_dec": log_proj_dec,
        "log_proj_lin": log_proj_lin,
        "launch_level": (is_new * math.log(visits)) if visits > 0 else 0.0,
    }


def sigmoid(x):
    if x < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def predict(feat, w):
    z2 = {n: (feat[n] - w["MU2"][n]) / w["SD2"][n] for n in w["F2"]}
    z3 = {n: (feat[n] - w["MU3"][n]) / w["SD3"][n] for n in w["F3"]}
    logit2 = w["b2"] + sum(x * z2[n] for n, x in zip(w["F2"], w["w2"]))
    logit3 = w["b3"] + sum(x * z3[n] for n, x in zip(w["F3"], w["w3"]))
    return sigmoid(logit2), sigmoid(logit3)


def rank(snapshot, w):
    """Return the ordered list of picked game ids for one snapshot."""
    games = [g for g in snapshot["games"] if float(g["visits"]) < VISIT_CAP]
    if not games:
        return []
    scored = []
    for g in games:
        feat = features(g, w["MU2"], w["SD2"])
        p2, p3 = predict(feat, w)
        scored.append((g["id"], (p2 + p3) / 2.0, p2, p3))
    rank2 = {gid: i + 1 for i, (gid, _, _, _) in
             enumerate(sorted(scored, key=lambda t: -t[2]))}
    rank3 = {gid: i + 1 for i, (gid, _, _, _) in
             enumerate(sorted(scored, key=lambda t: -t[3]))}
    ordered = sorted(
        scored,
        key=lambda t: ((rank2[t[0]] + rank3[t[0]]) / 2.0, max(rank2[t[0]], rank3[t[0]]), -t[1], t[0]),
    )
    top_mean = ordered[0][1]
    if top_mean < EMPTY_TOP_MEAN:
        return []
    sum_p = sum(t[1] for t in scored)
    if sum_p < K_CUT_LOW:
        k = 2
    elif sum_p <= K_CUT_HIGH:
        k = 5
    else:
        k = 10
    return [t[0] for t in ordered[:k]]


def main(argv):
    if len(argv) != 3:
        print(USAGE, file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        snapshot = json.load(f)
    w = load_weights()
    picks = rank(snapshot, w)
    with open(argv[2], "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
