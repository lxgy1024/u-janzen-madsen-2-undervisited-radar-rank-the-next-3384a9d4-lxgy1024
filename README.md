# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lxgy1024/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-lxgy1024/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lxgy1024/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-lxgy1024/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster that reads one snapshot of game records and ranks the
games under 25,000 total visits most likely to pass 100,000 visits within the
30 days after the snapshot.

For each test the program reads the snapshot from `/input/<id>.in` and writes
its answer, `{"ranked": [...]}`, to `/output/<id>.out`.

How it works:

- Every eligible game (total visits under 25,000) is scored by a logistic
  model over features drawn from its record: recent daily level, log-linear
  growth slope of its daily visits, favourite share, average session length,
  age, acceleration, spike share, and a damped 30-day projection of its
  trajectory against the 100,000-visit line. The model was fitted on the
  kit's twelve public practice snapshots, whose outcomes are known.
- A snapshot-level check estimates whether the week is a dead week: when the
  established games' growth slopes are broadly negative, the program answers
  with an empty list instead of guessing.
- Otherwise it returns the highest-scoring games, up to ten, likeliest first.

Run it with Python 3.13:

```
python3 main.py
```

(with the case's input mounted at `/input` and a writable `/output`.)
