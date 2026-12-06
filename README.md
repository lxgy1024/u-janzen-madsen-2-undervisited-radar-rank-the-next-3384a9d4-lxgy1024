[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lxgy1024/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-lxgy1024/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lxgy1024/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-lxgy1024/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — rank the next breakout, v3

`main.py` (Python 3, standard library only) reads a snapshot of game
records from `/input/<id>.in` and writes a ranked list of at most ten
game ids to `/output/<id>.out`: the games under 25,000 total visits it
expects to pass 100,000 visits within the 30 days after the snapshot,
likeliest first.

How it works:

- **Regression, not classification.** A gradient-boosted ensemble of
  60 depth-3 trees predicts each eligible game's *final* visit count
  (in log space) from thirteen features of its record: recent level,
  growth slope, favourite share, session length, size, age, last-day
  ratio, acceleration, spike share, the gap to the target line, a
  damped 30-day projection margin, the window trend, and a
  growth-by-level interaction. The practice snapshots publish every
  game's true final count, so the ensemble trains on all ~2,300
  eligible games rather than the 68 binary breakout labels. The
  breakout probability is the log-normal tail of the prediction past
  100,000, using the ensemble's residual spread.
- **The list length is chosen, not fixed at ten.** Every wrong pick
  dilutes the score, so the program lists exactly as many games as
  maximises the expected score under a prior over the week's breakout
  count. The prior comes from the snapshot itself: the median growth
  slope of the established games betrays the kind of week (dead,
  quiet, normal, viral), each kind has its own breakout-count range,
  and a week read as dead is answered with an empty list.

Validation (practice only): fitted on the twelve public practice
snapshots, the program passes all 13 public examples under the kit's
own checker (100/100 dev points), is byte-identical across repeated
runs, and answers a largest-size snapshot (340 games) in about
0.05 s of the 2 s cap. Held-out cross-validation on the practice
snapshots estimated a materially higher hidden-test score than the
classifier it replaces; the blind rounds decide.
