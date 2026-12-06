# Undervisited Radar — Roblox Breakout Forecaster

Entry for make.fun's **"Undervisited Radar: Rank the Next Roblox Breakout"**
bounty ($500 in USDC). Given one snapshot of Roblox games, it ranks the
under-25,000-visit games most likely to pass 100,000 total visits within
the next 30 days.

## Run

```sh
python3 main.py
```

The grader mounts one snapshot at `/input/<id>.in` (stdin is closed) and
reads the answer from `/output/<id>.out`. Single file, Python standard
library only, ~0.01 s per case plus interpreter startup, fully
deterministic (no randomness, no network, no wall-clock input).

## Model

A game breaks out when its visits at the snapshot plus its visits over
the next 30 days reach 100,000, so every eligible game is scored by a
projected 30-day total and the highest projections are picked first:

- **Exponential growth fit** — a log-linear regression over the game's
  active days gives a daily growth rate and a fitted end level. The
  rate is averaged with a median-based rate (median of the last 3 days
  vs median of the first 3) so a one-day spike can't fake sustained
  growth, and the level is the smaller of the fitted level and the
  median of the last 3 days, so a spike at the end of the window can't
  inflate the forecast either.
- **Smoothness is decisive** — the effective rate is scaled by R²
  squared. True growers track a clean exponential; spike/fade games are
  noisy. In the practice data, strong-looking games with R² ≥ 0.7 broke
  out about 30% of the time, while the same profile with R² < 0.7 broke
  out never.
- **Short histories are discounted** — rates fitted from few points are
  scaled by (n−2)/(n+3). Games with fewer than 4 active days get no
  fitted rate; they are scored with a modest assumed launch rate
  (0.05/day) scaled by staying-power signals, because a young game
  already at a high daily level with strong favorites and long sessions
  is the only visible trace of a launch that takes off.
- **Staying power** — favorites/visits ratio (capped at 0.12) and
  average session length (capped at 25 min) lift the effective rate.
- **How many to pick** — the count of "strong" candidates (7+ active
  days, rate > 0.08, level > 200, R² ≥ 0.6) estimates the week's
  breakout count, and about half that many picks are emitted (capped at
  10, at least 2), because extra wrong picks inflate the DCG
  denominator. An empty list is emitted only when there is essentially
  no credible signal (at most 1 strong candidate and the established
  games' median rate clearly negative) — empty scores 1 on a
  no-breakout week but 0 on a breakout week, so the gate is strict.

## Practice results (DCG score, bar 0.4)

Verified locally against the kit's 12 public practice snapshots plus
the brief's example, using the scoring formula in `RULES.txt`:

| case | score | picks | breakouts | case | score | picks | breakouts |
|------|-------|-------|-----------|------|-------|-------|-----------|
| ex1  | 1.000 | 1     | 1         | p07  | 0.488 | 10    | 15        |
| p01  | 0.613 | 2     | 2         | p08  | 0.697 | 10    | 14        |
| p02  | 0.613 | 2     | 2         | p09  | 0.577 | 10    | 16        |
| p03  | 0.637 | 4     | 3         | p10  | 1.000 | 0     | 0         |
| p04  | 0.611 | 6     | 5         | p11  | 1.000 | 0     | 0         |
| p05  | 0.494 | 6     | 4         | p12  | 1.000 | 0     | 0         |
| p06  | 0.414 | 7     | 7         |      |       |       |           |

**13 of 13 cases pass the 0.4 bar. Mean over the 12 practice
snapshots: 0.679.** The three no-breakout weeks are all caught by the
empty-list gate (score 1.000 each). The weakest case is p07 (0.488, a
viral week with 15 breakouts where only 10 picks are allowed).
