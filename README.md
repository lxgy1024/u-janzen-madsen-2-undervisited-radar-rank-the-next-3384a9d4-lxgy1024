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

- **A calibrated probability for every eligible game.** A gradient-boosted
  ensemble of 250 depth-2 trees, fitted on the kit's twelve public practice
  snapshots (2,325 eligible games, outcomes known), scores each game under
  25,000 visits. Its seventeen features cover the game's recent daily level,
  log-linear growth over the full history and the last week, acceleration,
  spike share, age, favourite share and session length (the staying-power
  signals), and two 30-day trajectory projections — one growth-damped by the
  game's staying power, one flat — each set against the 100,000-visit line.
  The probabilities come out calibrated: summed over a snapshot they land
  close to that week's true breakout count, which the next step relies on.
- **A dead-week gate.** The median growth slope of the established
  (25,000+) games measures the platform's drift for the week. Dead weeks
  drift strongly negative (about −0.022 a day or worse in the practice
  data, against −0.012 or better for the quietest live weeks); when the
  drift falls under the gate, the program answers with an empty list,
  the only answer that scores in a week where nothing breaks out.
- **A chosen list length, not a fixed ten.** The score is diluted by every
  pick beyond the week's breakout count: in a quiet week with two
  breakouts, even a perfect top two earns only about 0.36 when padded to
  ten picks. So the program sums its probabilities into an expected
  breakout count, evaluates the expected score of each list length from
  1 to 10 under that count, and sends the best length — two or three
  names in a quiet week, the full ten in a viral one.

Everything is deterministic: no randomness anywhere, so repeated runs write
byte-identical answers, and a full snapshot scores in a fraction of a
second.

Run it with Python 3.13:

```
python3 main.py
```

(with the case's input mounted at `/input` and a writable `/output`.)
