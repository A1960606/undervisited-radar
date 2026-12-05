# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/A1960606/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/A1960606/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline program for the make.fun "Undervisited Radar" bounty: it reads one
snapshot of Roblox game records and ranks the games under 25,000 total visits
most likely to pass 100,000 visits within the next 30 days.

## How it works

For every eligible game the program estimates `P(final 30-day total >= 100000)`
with a group-wise log-multiplier model:

- `mult = (future 30-day visits) / (30 * l3)`, where `l3` is the game's recent
  3-day daily level; `need = (100000 - visits) / (30 * l3)` is the multiplier
  the game needs. A game breaks out iff its realized multiplier beats `need`.
- `log(mult)` is predicted by ridge regressions fitted separately for three
  age groups (launch `nact <= 1`, young `2-4`, established `>= 5`) on features
  for recent level, growth slope, persistence (favorites share, session
  length), one-day-spike discounting, and platform drift (the daily-visits
  trend of established >=25k games, which reveals quiet / normal / viral
  weeks). Fitted coefficients are inlined as constants in `main.py`.
- `P = NormalCDF((mu - log(need)) / sd)` per group. Picks are ranked by P and
  the list length is chosen to maximize the expected contest score under a
  drift-conditioned prior over the breakout count — including emitting an
  empty list for no-breakout weeks.

The model was fitted and validated on the kit's 12 public practice snapshots
(leave-one-case-out mean score 0.642 vs 0.654 in-sample, so it generalizes
rather than overfits). It is deterministic, standard-library only, and runs
each snapshot in well under the 2-second cap (~0.05–0.2 s).

## Run it

The grader places snapshots in `/input/<id>.in` and reads answers from
`/output/<id>.out`; the program processes every `.in` file it finds:

```sh
python3 main.py              # /input -> /output
python3 main.py IN_DIR OUT_DIR   # explicit directories
```

Each answer is `{"ranked": ["g123", ...]}` with at most 10 eligible game ids,
surest first.
