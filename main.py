#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date", "games": [...]}) and writes a ranked
list of at most 10 eligible game ids (visits < 25,000) most likely to pass
100,000 visits within 30 days of the snapshot.

Model: blend (rank-average) of two logistic regressions over per-game
features of the 14 daily visit counts, fitted offline. The weights live in
final_weights.json next to this file. V2 uses 20 features, V3 uses 26
features. A regime gate adapts the list length
k = (2, 5, 10) to the week's predicted breakout count (the sum of the
two models' mean probabilities over eligible games), and outputs an
empty list when the best candidate is too weak to be a breakout at all.

Usage:
    python3 main.py <input.in> <output.out>
    python3 main.py            # fallback: /input/*.in -> /output/<id>.out

Standard library only, deterministic, no network.
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS_PATH = HERE / "final_weights.json"

TARGET_VISITS = 100_000
ELIGIBLE_MAX = 25_000

# Constants baked into the slope_fav / slope_sess definitions (training
# means and sds of fav and sess).
FAV_MU = 0.05246721
FAV_SD = 0.02984697
SESS_MU = 1.38987097
SESS_SD = 0.77481357

# Empty-list threshold: the best candidate's mean probability must reach
# this, or the week is treated as having no breakout. (Validated: 0.13
# keeps every breakout week and empties only the weakest none-week.)
NONE_TOP_MAX = 0.13


def ols_slope(xs, ys):
    """Ordinary-least-squares slope of ys against xs (0 if degenerate)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    if den == 0.0:
        return 0.0
    return num / den


def sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def safe_log(x):
    """log(x) with a floor so flat-zero games stay finite."""
    return math.log(x) if x > 0.0 else math.log(1e-12)


def load_weights():
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def compute_features(game):
    """Per-game features from the 14 daily visit counts and the snapshot."""
    d = [float(v) for v in game["daily_visits"]]
    lg = [math.log1p(v) for v in d]
    tot = sum(d)
    tail = d[-7:]
    m7 = sum(tail) / len(tail) if tail else 0.0
    head = d[:7]
    mf = sum(head) / len(head) if head else 0.0

    visits = float(game["visits"])
    fav = float(game["favorites"]) / visits if visits > 0.0 else 0.0
    # Session length is scaled to tens of minutes.
    sess = float(game["avg_session_min"]) / 10.0
    days = int(game["days_since_release"])
    is_new = 1.0 if days <= 3 else 0.0

    # slope: OLS of log1p(daily) against the day index, using only days
    # with visits > 0 (original indices); fewer than 2 such days -> 0.
    xs = []
    ys = []
    for i, v in enumerate(d):
        if v > 0.0:
            xs.append(float(i))
            ys.append(lg[i])
    slope = ols_slope(xs, ys) if len(xs) >= 2 else 0.0

    # slope7: OLS of the last 7 log1p values against 0..6, zeros included.
    lg7 = lg[-7:]
    slope7 = ols_slope([float(i) for i in range(len(lg7))], lg7)

    last = d[-1] if d else 0.0
    need = TARGET_VISITS - visits
    if need <= 0.0:
        need = 1.0
    log_last = math.log1p(last)
    cov_r7 = safe_log(m7 * 30.0 / need)

    # Interquartile-style spread of the last week, scaled by its mean.
    cv7 = 0.0
    if len(tail) >= 6 and m7 > 0.0:
        s = sorted(tail)
        cv7 = (s[5] - s[1]) / m7

    nz_tail = [v for v in tail if v > 0.0]
    if nz_tail:
        spike_ratio = max(nz_tail) / (sum(nz_tail) / len(nz_tail)) - 1.0
    else:
        spike_ratio = 0.0

    g = slope7 / 7.0
    proj_exp = m7 * 30.0 * math.exp(max(-50.0, min(50.0, g * 30.0)))
    proj_dec = m7 * 30.0 * math.exp(max(-50.0, min(50.0, g * 15.0)))

    if mf > 0.0:
        r7_over_first = m7 / mf
    elif m7 <= 0.0:
        r7_over_first = 1.0
    else:
        r7_over_first = m7

    last3_mean = sum(d[-3:]) / len(d[-3:]) if d else 0.0
    first7_max = max(head) if head else 0.0
    faded = 1.0 if last3_mean < 0.45 * first7_max else 0.0

    return {
        "log_r7": math.log1p(m7),
        "log_last": log_last,
        "slope": slope,
        "slope2": slope * slope,
        "slope7": slope7,
        "slope_fav": slope * (fav - FAV_MU) / FAV_SD,
        "slope_sess": slope * (sess - SESS_MU) / SESS_SD,
        "fav": fav,
        "sess": sess,
        "log_days": math.log(max(days, 1)),
        "is_new": is_new,
        "new_last": is_new * log_last,
        "maxshare": (max(d) / tot) if tot > 0.0 else 0.0,
        "faded": faded,
        "cv7": cv7,
        "last_over_r7": (last / m7) if m7 > 0.0 else 0.0,
        "log_need": safe_log(need),
        "cov_r7": cov_r7,
        "r7_over_first": r7_over_first,
        "slope_new": slope * is_new,
        "spike_ratio": spike_ratio,
        "post_peak": (sum(tail) / tot) if tot > 0.0 else 0.0,
        "recent_ratio": math.log(last / m7) if last > 0.0 and m7 > 0.0 else 0.0,
        "log_proj_exp": safe_log(proj_exp / need),
        "log_proj_dec": safe_log(proj_dec / need),
        "log_proj_lin": cov_r7,
        "launch_level": is_new * math.log(visits) if visits > 0.0 else 0.0,
    }


def model_probability(feats, names, mu, sd, weights, bias, win_bounds=None):
    """Logistic probability; win_bounds clips named features first (V3)."""
    total = bias
    for i, name in enumerate(names):
        v = feats[name]
        if win_bounds is not None and name in win_bounds:
            lo, hi = win_bounds[name]
            if v < lo:
                v = lo
            elif v > hi:
                v = hi
        total += weights[i] * (v - mu[name]) / sd[name]
    return sigmoid(total)


def rank_games(games, w):
    """Score every eligible game and return the gated ranked id list."""
    mu2, sd2 = w["MU2"], w["SD2"]
    mu3, sd3 = w["MU3"], w["SD3"]

    scored = []
    for game in games:
        if float(game["visits"]) >= ELIGIBLE_MAX:
            continue
        feats = compute_features(game)
        p2 = model_probability(
            feats, w["F2"], mu2, sd2, w["w2"], w["b2"]
        )
        # V3: raw features, z-normalised with MU3/SD3 (no winsorize —
        # validated better than the winsorized variant on all 13 cases).
        p3 = model_probability(
            feats, w["F3"], mu3, sd3, w["w3"], w["b3"]
        )
        scored.append(
            {
                "id": str(game["id"]),
                "p2": p2,
                "p3": p3,
                "mean": (p2 + p3) / 2.0,
            }
        )

    if not scored:
        return []

    # Rank-average of the two models (rank 1 = highest probability).
    by_p2 = sorted(scored, key=lambda s: (-s["p2"], -s["p3"], s["id"]))
    by_p3 = sorted(scored, key=lambda s: (-s["p3"], -s["p2"], s["id"]))
    rank2 = {s["id"]: r + 1 for r, s in enumerate(by_p2)}
    rank3 = {s["id"]: r + 1 for r, s in enumerate(by_p3)}
    for s in scored:
        s["avg_rank"] = (rank2[s["id"]] + rank3[s["id"]]) / 2.0
    ordered = sorted(
        scored, key=lambda s: (s["avg_rank"], -s["mean"], -s["p3"], s["id"])
    )

    # Regime gate: empty when the best candidate is too weak; otherwise
    # the list length follows the week's predicted breakout count (the
    # sum of the two models' mean probabilities over eligible games).
    top1 = max(s["mean"] for s in scored)
    if top1 < NONE_TOP_MAX:
        return []
    expected = sum(s["mean"] for s in scored)
    if expected < 3.0:
        k = 2
    elif expected <= 4.5:
        k = 5
    else:
        k = 10
    return [s["id"] for s in ordered[:k]]


def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    weights = load_weights()
    ranked = rank_games(snapshot.get("games", []), weights)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        process(argv[1], argv[2])
        return 0
    in_dir = Path("/input")
    out_dir = Path("/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in sorted(in_dir.glob("*.in")):
        process(in_path, out_dir / (in_path.stem + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
