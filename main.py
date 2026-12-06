#!/usr/bin/env python3
"""Undervisited Radar -- rank the next Roblox breakout.

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty. Reads one snapshot from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out. Python standard library only,
no randomness, no network, deterministic output.

How it ranks
------------
A game breaks out when its visits at the snapshot plus its visits over
the next 30 days reach 100,000, so every eligible game (visits < 25,000)
is scored by a projected 30-day total and the highest projections win.

* Growth is exponential. A log-linear regression over the game's active
  days gives a daily growth rate and a fitted end level. The regression
  rate is averaged with a median rate -- log of (median of last 3 days
  over median of first 3 days) divided by the span between them -- so a
  single spike day cannot fake sustained growth. The projected level is
  the lower of the fitted level and the median of the last 3 days, so a
  spike at the end of the window cannot inflate the forecast either.
* Smoothness decides. Real growers track a clean exponential, so the
  effective rate is scaled by R-squared raised to a power. In the
  practice snapshots, strong-looking games with R^2 >= 0.7 broke out
  about 30% of the time; the same profile with R^2 < 0.7 broke out
  never. Noise is the single best tell for a spike or a fade.
* Short histories are discounted. A rate fitted from 4 points is worth
  far less than one from 14, scaled by (n - 2) / (n + 3). Games with
  fewer than 4 active days get no fitted rate at all; they are scored
  with a modest assumed launch rate, scaled up by staying-power
  signals, because a young game already at a high daily level with
  strong favorites and long sessions is the only visible trace of a
  launch that takes off.
* Staying power matters. Favorites share (favorites / visits) and
  average session length lift the effective rate: among strong growers,
  high favorites share and long sessions roughly double the breakout
  rate.
* How many to pick. The count of "strong" candidates (7+ active days,
  rate > 0.08, level > 200, R^2 >= 0.6) estimates the week's breakout
  count -- practice weeks ran quiet 4-8, normal 11-14, viral 20-27,
  no-breakout 0-1. About half that many picks are emitted (capped at
  10, at least 2), because extra wrong picks inflate the DCG
  denominator. An empty list is emitted only when there is essentially
  no credible signal: at most one strong candidate and the established
  games' median rate clearly negative. Empty scores 1 on a
  no-breakout week but 0 on a breakout week, so the gate is strict.
"""

import json
import math
import os
from collections import namedtuple

IN_DIR = "/input"
OUT_DIR = "/output"

ELIGIBLE_VISITS = 25000
MAX_PICKS = 10
BREAKOUT_TARGET = 100000
HORIZON_DAYS = 30

# Model constants, tuned on the 12 public practice snapshots.
MAX_RATE = 0.25          # fastest daily growth projected forward
SMOOTH_POWER = 2.0       # exponent on R^2 when scaling the effective rate
FAV_WEIGHT = 0.3         # retention weight on favorites share (capped at 0.12)
SESS_WEIGHT = 0.2        # retention weight on session length (capped at 25 min)
YOUNG_RATE = 0.05        # assumed daily growth for games with < 4 active days
MIN_ACTIVE_DAYS = 4
STRONG_MIN_DAYS = 7
STRONG_RATE = 0.08
STRONG_LEVEL = 200.0
STRONG_R2 = 0.6        # R^2 floor for a "strong" candidate (pick-count signal only)
EMPTY_STRONG_MAX = 1
EMPTY_BIG_MEDIAN_RATE = -0.015

Trend = namedtuple("Trend", "rate level r2 n_active")


def _median(seq):
    """Median of a non-empty sequence of numbers."""
    ordered = sorted(seq)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _trend(daily_visits, days_since_release):
    """Log-linear exponential fit over a game's active days.

    Days before release are zeros and carry no signal, so only the
    trailing ``days_since_release`` entries are fitted. Returns a Trend
    of (blended daily rate, end level, R^2 of the fit, active days).
    """
    window = daily_visits[-days_since_release:] if days_since_release < len(daily_visits) else list(daily_visits)
    n = len(window)
    if n == 0:
        return Trend(0.0, 0.0, 0.0, 0)
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in window]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    rate = cov / var_x if var_x else 0.0
    intercept = mean_y - rate * mean_x
    total_var = sum((y - mean_y) ** 2 for y in ys)
    resid_var = sum((y - (intercept + rate * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - resid_var / total_var if total_var > 0 else 0.0
    fitted_end = math.exp(intercept + rate * (n - 1)) - 1.0
    level = max(0.0, min(fitted_end, _median(window[-3:])))
    if n >= 6:
        # Median rate: last-3 median vs first-3 median over the span.
        early = _median(window[:3])
        late = _median(window[-3:])
        med_rate = math.log((late + 1.0) / (early + 1.0)) / max(1, n - 3)
    else:
        med_rate = rate
    return Trend(0.5 * rate + 0.5 * med_rate, level, r2, n)


def _future_total(level, rate):
    """Sum of daily visits over the next HORIZON_DAYS days at ``rate``."""
    rate = min(max(rate, 0.0), MAX_RATE)
    if rate < 0.005:
        return level * HORIZON_DAYS
    growth = 1.0 + rate
    total = 0.0
    term = growth
    for _ in range(HORIZON_DAYS):
        total += term
        term *= growth
    return level * total


def _retention_boost(fav_share, session_min):
    """Staying-power multiplier from favorites share and session length."""
    fav = min(max(fav_share, 0.0), 0.12) / 0.12
    sess = min(max(session_min, 0.0), 25.0) / 25.0
    return 1.0 + FAV_WEIGHT * fav + SESS_WEIGHT * sess


def _forecast(game):
    """Projected 30-day total for one eligible game, plus its trend."""
    daily = game["daily_visits"]
    visits = game["visits"]
    fav_share = game["favorites"] / visits if visits > 0 else 0.0
    session = game["avg_session_min"]
    trend = _trend(daily, game["days_since_release"])
    if trend.n_active >= MIN_ACTIVE_DAYS:
        shrink = (trend.n_active - 2.0) / (trend.n_active + 3.0)
        smooth = max(trend.r2, 0.0) ** SMOOTH_POWER
        eff_rate = trend.rate * shrink * smooth * _retention_boost(fav_share, session)
        total = _future_total(trend.level, eff_rate) + visits
    else:
        # Too little history for a fitted rate: assume a modest launch
        # rate, scaled by the same staying-power signals.
        fav_scale = 0.7 + 0.6 * min(max(fav_share, 0.0), 0.12) / 0.12
        sess_scale = 0.8 + 0.4 * min(max(session, 0.0), 25.0) / 25.0
        total = _future_total(trend.level, YOUNG_RATE * fav_scale * sess_scale) + visits
    return total, trend


def _is_strong(total_trend):
    _, trend = total_trend
    return (
        trend.n_active >= STRONG_MIN_DAYS
        and trend.rate > STRONG_RATE
        and trend.level > STRONG_LEVEL
        and trend.r2 >= STRONG_R2
    )


def rank_snapshot(snapshot):
    """Rank the eligible games of one snapshot, likeliest breakout first."""
    forecasts = []
    big_rates = []
    for game in snapshot.get("games", []):
        if game.get("visits", 0) >= ELIGIBLE_VISITS:
            # Established games are not pickable; their trend only feeds
            # the week-kind signal used for the empty-list gate.
            big_rates.append(_trend(game["daily_visits"], game["days_since_release"]).rate)
            continue
        total, trend = _forecast(game)
        forecasts.append((total, game["id"], trend))
    # Highest projected total first; game id breaks ties deterministically.
    forecasts.sort(key=lambda item: (-item[0], item[1]))

    n_strong = sum(1 for item in forecasts if _is_strong((item[0], item[2])))
    median_big = _median(big_rates) if big_rates else 0.0

    if n_strong <= EMPTY_STRONG_MAX and median_big < EMPTY_BIG_MEDIAN_RATE:
        return []
    if n_strong <= EMPTY_STRONG_MAX:
        # Weak but not clearly dead week: hedge with the top 2.
        n_picks = 2
    else:
        n_picks = min(MAX_PICKS, max(2, round(n_strong * 0.5)))
    return [game_id for _, game_id, _ in forecasts[:n_picks]]


def main():
    try:
        names = sorted(n for n in os.listdir(IN_DIR) if n.endswith(".in"))
    except OSError:
        names = []
    if not names:
        return
    in_name = names[0]
    in_path = os.path.join(IN_DIR, in_name)
    out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
    out_path = os.path.join(OUT_DIR, out_name)
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            ranked = rank_snapshot(json.load(handle))
    except Exception:
        ranked = []
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"ranked": ranked}, handle)
            handle.write("\n")
    except OSError:
        pass


if __name__ == "__main__":
    main()
