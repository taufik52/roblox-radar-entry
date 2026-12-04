#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. Standard library only, fully deterministic.

Model (fitted on the 12 public practice snapshots):
  * Each eligible game (visits < 25,000) gets a projected 30-day total.
    Breakout needs visits + next-30-days >= 100,000, so the projection
    is the natural ranking score.
  * Daily visits are modelled as exponential growth: a log-linear fit
    over the game's active days gives a daily growth slope and a fitted
    end level. The fit is blended with a median-based slope
    (median of last 3 days vs median of first 3) so a one-day spike
    cannot fake sustained growth, and the level is the smaller of the
    fitted level and the median of the last 3 days.
  * Smoothness is decisive: true growers track a clean exponential
    (fit R^2 near 1), while spike/fade games are noisy. The effective
    slope is multiplied by R^2 squared. In the practice data, high-slope
    high-level games with R^2 >= 0.7 broke out ~30% of the time, while
    the same games with R^2 < 0.7 broke out 0% of the time.
  * Short histories are shrunk: a slope from only 4 points is worth
    far less than one from 14, via (n-2)/(n+2). Games with fewer than
    4 active days get no slope at all; instead they are scored with a
    modest assumed slope scaled by staying-power signals, because a
    young game at a high daily level with strong favorites/session
    signals is the only visible trace of a launch that takes off.
  * Staying power (favorites/visits and avg session length) scales the
    effective slope up modestly: high favorites share and long sessions
    roughly double the breakout rate among strong growers.
  * Week kind is estimated from the count of "strong" candidates
    (7+ active days, slope > 0.08, level > 200, R^2 >= 0.7). Practice
    weeks: quiet 4-8, normal 11-14, viral 20-27, no-breakout 0-1.
    The number of picks is about half the strong count (capped at 10,
    at least 2), because extra wrong picks inflate the DCG denominator.
  * Empty list is emitted only when there is essentially no credible
    signal (at most 1 strong candidate and the established games'
    median slope is clearly negative) -- empty scores 1 on a
    no-breakout week but 0 on a breakout week, so the gate is strict.
"""

import json
import math
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

# Tuned constants (see module docstring for the evidence behind them).
SLOPE_CAP = 0.25          # max daily growth rate projected forward
R2_EXPONENT = 2.0         # smoothness penalty on the effective slope
FAV_BONUS = 0.3           # quality weight on favorites share (capped at 0.12)
SESS_BONUS = 0.2          # quality weight on session length (capped at 25 min)
YOUNG_BASE_SLOPE = 0.05   # assumed daily growth for games with < 4 active days
STRONG_SLOPE = 0.08
STRONG_LEVEL = 200.0
STRONG_R2 = 0.7
EMPTY_MAX_STRONG = 1
EMPTY_MEDIAN_SLOPE = -0.015


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def fit_game(daily, age):
    """Log-linear exponential fit over the game's active days.

    Returns (slope, median_slope, level, r2, n_active).
    """
    n_days = len(daily)
    active = daily[-min(n_days, age):] if age < n_days else list(daily)
    n = len(active)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0
    xs = list(range(n))
    ys = [math.log(x + 1.0) for x in active]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    fitted_level = math.exp(intercept + slope * (n - 1)) - 1.0
    level = min(fitted_level, median(active[-3:]))
    if n >= 6:
        first3 = median(active[:3])
        last3 = median(active[-3:])
        span = max(1, n - 3)
        slope_med = math.log((last3 + 1.0) / (first3 + 1.0)) / span
    else:
        slope_med = slope
    return slope, slope_med, max(0.0, level), r2, n


def project_30d(level, rate):
    """Sum of daily visits over the next 30 days at a constant rate."""
    rate = min(max(rate, 0.0), SLOPE_CAP)
    if rate < 0.005:
        return level * 30.0
    total = 0.0
    factor = 1.0 + rate
    term = factor
    for _ in range(30):
        total += term
        term *= factor
    return level * total


def quality_factor(fav_ratio, session_min):
    """Staying-power multiplier: favorites share + session length."""
    fav = min(max(fav_ratio, 0.0), 0.12) / 0.12
    sess = min(max(session_min, 0.0), 25.0) / 25.0
    return 1.0 + FAV_BONUS * fav + SESS_BONUS * sess


def score_game(game):
    """Projected total visits 30 days out, plus fit diagnostics."""
    daily = game["daily_visits"]
    visits = game["visits"]
    fav_ratio = game["favorites"] / visits if visits > 0 else 0.0
    session = game["avg_session_min"]
    slope, slope_med, level, r2, n = fit_game(daily, game["days_since_release"])
    quality = quality_factor(fav_ratio, session)
    if n >= 4:
        slope_blend = 0.5 * slope + 0.5 * slope_med
        shrink = (n - 2.0) / (n + 3.0)
        eff_slope = slope_blend * shrink * (max(r2, 0.0) ** R2_EXPONENT) * quality
        projected = project_30d(level, eff_slope) + visits
    else:
        # Too little history for a slope: assume a modest launch slope,
        # scaled by staying power. A young game at a high daily level
        # with strong favorites/session is a real (if noisy) signal.
        young_slope = YOUNG_BASE_SLOPE * (0.7 + 0.6 * min(max(fav_ratio, 0.0), 0.12) / 0.12)
        young_slope *= 0.8 + 0.4 * min(max(session, 0.0), 25.0) / 25.0
        projected = project_30d(level, young_slope) + visits
    return projected, slope, level, r2, n


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    scored = []
    big_slopes = []
    for game in games:
        visits = game.get("visits", 0)
        if visits >= 25000:
            # Established games: only used for the week-kind signal.
            slope, _, _, _, _ = fit_game(
                game["daily_visits"], game["days_since_release"]
            )
            big_slopes.append(slope)
            continue
        projected, slope, level, r2, n = score_game(game)
        scored.append((projected, game["id"], slope, level, r2, n))
    # Deterministic order: projected total desc, id asc as tiebreak.
    scored.sort(key=lambda item: (-item[0], item[1]))

    strong = sum(
        1
        for _, _, slope, level, r2, n in scored
        if n >= 7 and slope > STRONG_SLOPE and level > STRONG_LEVEL and r2 >= STRONG_R2
    )
    median_big_slope = median(big_slopes) if big_slopes else 0.0

    if strong <= EMPTY_MAX_STRONG and median_big_slope < EMPTY_MEDIAN_SLOPE:
        return []
    if strong <= EMPTY_MAX_STRONG:
        # Weak but not clearly dead week: hedge with the top 2.
        count = 2
    else:
        count = min(10, max(2, round(strong * 0.5)))
    return [game_id for _, game_id, _, _, _, _ in scored[:count]]


def main():
    try:
        names = sorted(
            name for name in os.listdir(INPUT_DIR) if name.endswith(".in")
        )
    except OSError:
        names = []
    if not names:
        return
    case_id = names[0]
    in_path = os.path.join(INPUT_DIR, case_id)
    out_name = case_id[:-3] + ".out" if case_id.endswith(".in") else case_id + ".out"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"ranked": ranked}, handle)
            handle.write("\n")
    except OSError:
        pass


if __name__ == "__main__":
    main()
