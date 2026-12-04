# Undervisited Radar — Rank the Next Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lxgy1024/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-lxgy1024/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lxgy1024/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-lxgy1024/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A self-contained Python forecaster. It reads one snapshot of game records
and names the games that are still under 25,000 total visits yet look most
likely to reach 100,000 visits within the 30 days after the snapshot.

For each case the program reads `/input/<id>.in` and writes its answer,
`{"ranked": [...]}`, to `/output/<id>.out` — at most ten ids, likeliest
first.

How it works:

- Each eligible game is turned into thirteen features: its recent daily
  level, the log-linear growth slope of its daily visits, favourite share,
  average session length, total visits and age, the last day's share of the
  recent level, short-term acceleration, spike share, the daily gain the
  100,000 line demands, a damped 30-day projection of its trajectory, the
  trend across the visit window, and a growth-by-level interaction.
- A gradient-boosted ensemble of depth-2 trees, fitted on the bounty's
  twelve public practice snapshots plus its worked example, turns those
  features into a breakout probability.
- Before ranking, the snapshot itself is checked for a dead week: if the
  established games' growth slopes are broadly negative (median below the
  fitted cut), the answer is an empty list.
- The program is deterministic — no randomness, ties broken by game id.

Run it with Python 3.13:

```
python3 main.py
```

(with the case's input mounted at `/input` and a writable `/output`.)
