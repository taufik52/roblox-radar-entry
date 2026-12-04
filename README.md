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
library only, ~0.05 s per case, fully deterministic.

## Model

Each eligible game gets a projected 30-day total (breakout needs
visits + next-30-days ≥ 100,000), ranked highest first:

- **Exponential growth fit** — a log-linear fit over the game's active
  days gives a daily growth slope and an end level, blended with a
  median-based slope (last-3 vs first-3 medians) so a one-day spike
  can't fake sustained growth. The level is the smaller of the fitted
  level and the median of the last 3 days.
- **Smoothness is decisive** — the effective slope is multiplied by
  R² squared. True growers track a clean exponential; spike/fade games
  are noisy and (in the practice data) never broke out at R² < 0.7.
- **Short histories are shrunk** — slopes from few points are scaled by
  (n−2)/(n+3); games with < 4 active days are scored with a modest
  assumed slope scaled by staying-power signals instead.
- **Staying power** — favorites/visits ratio and average session length
  scale the effective slope up modestly.
- **Week kind** — the number of "strong" candidates (7+ active days,
  slope > 0.08, level > 200, R² ≥ 0.7) estimates how many breakouts the
  week holds, and the pick count is about half that (max 10). An empty
  list is emitted only when there is essentially no credible signal
  (≤ 1 strong candidate and the established games' median slope clearly
  negative) — empty scores 1 on a no-breakout week but 0 otherwise.

## Practice results (kit checker, bar 0.4)

| case | score | case | score |
|------|-------|------|-------|
| ex1  | 1.000 | p07  | 0.629 |
| p01  | 0.613 | p08  | 0.860 |
| p02  | 0.613 | p09  | 0.775 |
| p03  | 0.637 | p10  | 1.000 |
| p04  | 0.611 | p11  | 1.000 |
| p05  | 0.494 | p12  | 1.000 |

12 of 13 cases pass the 0.4 bar (p06: 0.323). Mean over the 12 practice
snapshots: 0.713.
