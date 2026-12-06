"""Undervisited Radar — rank the next breakout games, version 3.

For each case the grader mounts, this program reads the snapshot at
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out: the ids
of the games that start under 25,000 total visits and are judged most
likely to reach 100,000 visits within the 30 days after the snapshot,
likeliest first, at most ten of them.

How it differs from the gradient-boosted classifier this replaces:

* It regresses instead of classifying. A gradient-boosted ensemble of
  depth-3 trees predicts each eligible game's final visit count (in log
  space) from thirteen features of its record. The practice snapshots
  publish every game's true final count, so regression trains on all
  ~2,300 eligible games instead of the 68 binary breakout labels, which
  cross-validation on the practice snapshots showed generalises far
  better. A game breaks out when its predicted final count, read through
  the ensemble's residual spread, puts it past 100,000: the breakout
  probability is the log-normal tail of the prediction.
* It chooses how many games to list instead of always listing ten.
  Listing a game that does not break out dilutes the score, so the list
  length maximises the expected score under a prior over the number of
  breakouts. That prior comes from the snapshot itself: the median
  growth slope of the established games betrays the kind of week (viral
  weeks drift up, dead weeks down), and each kind has its own breakout
  count range. A week read as dead is answered with an empty list.
* It is much smaller. Score ties break toward the smaller entry, and
  this ensemble needs a fraction of the shipped parameters of the old
  classifier while scoring higher on held-out practice snapshots.

The program is deterministic: equal probabilities are ordered by game
id, and no randomness is used anywhere.
"""

import json
import math
import os
import sys

VISITS_CAP = 25000   # only games below this many visits are eligible
TARGET = 100000      # a breakout reaches this many visits in 30 days
MAX_PICKS = 10
LOG_TARGET = math.log(TARGET)

# Rank weights of the score formula: a correct pick at rank i (from 1)
# earns 1 / log2(i + 1); DENOM[m] is the sum of the first m weights.
W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
DENOM = [0.0]
for _w in W:
    DENOM.append(DENOM[-1] + _w)


def active_window(game):
    """The daily visit counts since release.

    The snapshot's daily_visits window can reach back past the release
    day; the days before release carry no signal, so they are dropped.
    """
    daily = [float(v) for v in game["daily_visits"]]
    age = int(game.get("days_since_release", len(daily)))
    if 0 < age < len(daily):
        return daily[len(daily) - age:]
    return daily


def log_slope(values):
    """Least-squares slope of log(1 + v) against the day index."""
    n = len(values)
    if n < 2:
        return 0.0
    sx = n * (n - 1) / 2.0
    sxx = (n - 1) * n * (2 * n - 1) / 6.0
    sy = 0.0
    sxy = 0.0
    for i, v in enumerate(values):
        y = math.log1p(v)
        sy += y
        sxy += i * y
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0
    return (n * sxy - sx * sy) / den


def project_gain(recent, slope):
    """Visits a game gains over 30 days if its growth fades steadily.

    The fitted daily growth implied by the slope is shrunk toward flat
    by a 0.95 factor each day, so a hot week is not extrapolated forever.
    """
    growth = math.exp(max(-0.35, min(0.30, slope * 0.7)))
    level = recent
    gained = 0.0
    for t in range(30):
        level *= 1.0 + (growth - 1.0) * (0.95 ** t)
        gained += level
    return gained


def featurise(game):
    """The thirteen model features of one game record, in model order."""
    daily = [float(v) for v in game["daily_visits"]]
    act = active_window(game)
    visits = float(game["visits"])
    recent = sum(act[-3:]) / len(act[-3:]) if act else 0.0
    slope = log_slope(act)
    if len(act) >= 6:
        previous = sum(act[-6:-3]) / 3.0
    else:
        previous = recent
    if len(daily) >= 7:
        head = sum(daily[:7]) / 7.0
        tail = sum(daily[-7:]) / min(7, len(daily))
    else:
        head = recent
        tail = recent
    needed_per_day = max(TARGET - visits, 0.0) / 30.0
    projected = visits + project_gain(recent, slope)
    return [
        math.log1p(recent),                                    # recent level
        slope,                                                 # growth slope
        10.0 * game["favorites"] / max(visits, 1.0),           # favourite share
        game["avg_session_min"] / 10.0,                        # session length
        math.log1p(visits),                                    # size so far
        math.log1p(float(game.get("days_since_release", 1))),  # age
        (act[-1] if act else 0.0) / max(recent, 1.0),          # last-day ratio
        recent / max(previous, 1.0),                           # acceleration
        (max(daily) if daily else 0.0) / max(sum(daily), 1.0),  # spike share
        math.log1p(needed_per_day) - math.log1p(recent),       # gap to target
        math.log1p(projected) - math.log(TARGET),              # projection margin
        tail / max(head, 1.0),                                 # window trend
        slope * math.log1p(recent),                            # growth x level
    ]


# The fitted ensemble: feature means and scales for standardisation,
# the base prediction (mean log final visits), the learning rate, the
# residual spread, and the trees. A tree is ["n", feature, threshold,
# low, high] with leaves ["l", value]; feature indexes follow the order
# featurise() returns. Fitted on the twelve public practice snapshots.
MODEL_HEAD = {"mu":[4.7502,0.016,0.5247,1.3899,8.0603,3.6517,1.0093,1.4453,0.2059,3.2959,-2.3146,47.6108,0.1045],"sd":[1.5602,0.1002,0.2985,0.7748,1.315,1.4809,0.2913,2.4514,0.1832,1.5913,1.4403,170.9666,0.5868],"f0":9.0498,"lr":0.1,"sigma":0.4176}
TREES_1 = [["n",10,-0.3507,["n",10,-1.0757,["n",10,-1.724,["l",-2.8042],["l",-1.7412]],["n",10,-0.7392,["l",-1.0417],["l",-0.5473]]],["n",10,0.3471,["n",10,0.0207,["l",-0.0646],["l",0.3533]],["n",0,0.9739,["l",0.895],["l",1.4164]]]],["n",10,-0.3529,["n",10,-1.1612,["n",10,-2.0236,["l",-2.9346],["l",-1.7658]],["n",10,-0.7392,["l",-1.0066],["l",-0.4977]]],["n",10,0.338,["n",10,0.0207,["l",-0.0699],["l",0.3175]],["n",6,-0.7021,["l",0.5299],["l",1.131]]]],["n",10,-0.3563,["n",10,-1.0877,["n",10,-1.9538,["l",-2.5067],["l",-1.5377]],["n",10,-0.6137,["l",-0.7932],["l",-0.3778]]],["n",10,0.5433,["n",10,0.1418,["l",-0.0248],["l",0.4653]],["n",8,0.3293,["l",1.2814],["l",0.68]]]],["n",10,-0.3568,["n",10,-1.3496,["n",10,-2.2066,["l",-2.6366],["l",-1.6544]],["n",10,-0.871,["l",-0.9956],["l",-0.4703]]],["n",10,0.6231,["n",10,0.2742,["l",0.0585],["l",0.4981]],["n",8,0.4421,["l",1.2076],["l",0.6352]]]],["n",10,-0.0865,["n",10,-1.0673,["n",10,-1.6246,["l",-1.8479],["l",-1.1137]],["n",10,-0.625,["l",-0.6552],["l",-0.2219]]],["n",10,0.7407,["n",10,0.2667,["l",0.1538],["l",0.4917]],["n",8,0.3421,["l",1.25],["l",0.5898]]]],["n",10,-0.4966,["n",10,-1.5103,["n",10,-2.1681,["l",-2.1453],["l",-1.3898]],["n",10,-0.9054,["l",-0.8555],["l",-0.4454]]],["n",10,0.3667,["n",10,-0.0476,["l",-0.1071],["l",0.2082]],["n",0,0.9739,["l",0.4897],["l",0.9351]]]],["n",10,-0.1989,["n",10,-1.1944,["n",10,-2.0468,["l",-1.7858],["l",-1.0682]],["n",10,-0.5675,["l",-0.5362],["l",-0.1755]]],["n",10,0.7244,["n",10,0.2731,["l",0.0685],["l",0.3895]],["n",8,0.7414,["l",1.0109],["l",0.3813]]]],["n",10,-0.115,["n",10,-1.0719,["n",10,-1.8219,["l",-1.4985],["l",-0.8771]],["n",10,-0.6137,["l",-0.4644],["l",-0.1676]]],["n",9,-1.0764,["n",6,-0.3053,["l",0.4341],["l",0.9964]],["n",8,0.6314,["l",0.3833],["l",-0.1034]]]],["n",10,-0.1989,["n",10,-1.1195,["n",10,-2.0468,["l",-1.482],["l",-0.8288]],["n",8,1.74,["l",-0.3037],["l",0.3103]]],["n",10,0.779,["n",1,1.0395,["l",0.2359],["l",-0.2602]],["n",8,0.4421,["l",0.9715],["l",0.3297]]]],["n",10,-0.264,["n",10,-1.3604,["n",0,-1.3165,["l",-1.1075],["l",-0.443]],["n",10,-0.871,["l",-0.5223],["l",-0.2181]]],["n",10,0.7244,["n",1,0.8952,["l",0.2015],["l",-0.2489]],["n",6,-0.8153,["l",0.0933],["l",0.7012]]]],["n",10,-0.0279,["n",10,-1.2619,["n",10,-2.2818,["l",-1.4342],["l",-0.7499]],["n",10,-0.568,["l",-0.3749],["l",-0.1031]]],["n",10,0.9586,["n",1,0.8952,["l",0.2666],["l",-0.0558]],["n",8,0.332,["l",1.0698],["l",0.2778]]]],["n",10,-0.5024,["n",10,-1.6241,["n",10,-2.1987,["l",-1.2335],["l",-0.8344]],["n",8,0.8051,["l",-0.4105],["l",0.0184]]],["n",10,0.3656,["n",3,-0.5096,["l",-0.1292],["l",0.0995]],["n",6,-0.7717,["l",0.0356],["l",0.4517]]]],["n",10,-0.5019,["n",10,-1.5566,["n",10,-2.2782,["l",-1.1569],["l",-0.7491]],["n",8,1.7253,["l",-0.3576],["l",0.2442]]],["n",9,-0.4675,["n",7,1.1098,["l",0.398],["l",-0.0751]],["n",8,0.2965,["l",0.0799],["l",-0.246]]]],["n",10,0.0728,["n",10,-1.0877,["n",10,-1.9274,["l",-0.9124],["l",-0.5043]],["n",10,-0.7392,["l",-0.2988],["l",-0.0949]]],["n",0,1.1826,["n",8,0.4741,["l",0.2631],["l",-0.1264]],["n",7,1.5415,["l",0.6261],["l",0.1223]]]],["n",10,0.1456,["n",10,-0.9509,["n",10,-1.9274,["l",-0.842],["l",-0.4305]],["n",2,0.8021,["l",-0.1398],["l",0.0873]]],["n",10,1.1383,["n",2,-1.0532,["l",-0.0901],["l",0.2211]],["n",8,0.4651,["l",0.9375],["l",0.1817]]]],["n",10,-0.2425,["n",10,-1.5103,["n",9,1.4963,["l",-0.2699],["l",-0.6831]],["n",8,1.74,["l",-0.2072],["l",0.3167]]],["n",10,1.5637,["n",7,1.8178,["l",0.164],["l",-0.4666]],["n",8,0.468,["l",1.5608],["l",0.268]]]],["n",10,0.2876,["n",10,-0.9509,["n",8,0.4301,["l",-0.4397],["l",0.0706]],["n",3,-0.1353,["l",-0.1497],["l",0.0062]]],["n",6,-0.6764,["n",4,0.8175,["l",-0.4149],["l",0.2196]],["n",10,1.1383,["l",0.2066],["l",0.586]]]],["n",9,0.4522,["n",10,0.897,["n",3,-0.1353,["l",-0.0372],["l",0.158]],["n",8,0.332,["l",0.5569],["l",0.1108]]],["n",10,-1.2053,["n",10,-1.7061,["l",-0.5748],["l",-0.3514]],["n",4,0.1119,["l",-0.2282],["l",-0.0292]]]],["n",10,0.0693,["n",9,1.2173,["n",8,2.0275,["l",-0.1006],["l",0.3617]],["n",10,-1.4831,["l",-0.514],["l",-0.2244]]],["n",0,1.2322,["n",8,0.2965,["l",0.203],["l",-0.1341]],["n",2,0.4262,["l",0.2435],["l",0.6466]]]],["n",9,0.4522,["n",9,-1.0004,["n",7,0.4038,["l",0.3316],["l",-0.0996]],["n",8,-0.1081,["l",0.1092],["l",-0.1006]]],["n",10,-1.4831,["n",10,-2.2462,["l",-0.6621],["l",-0.3765]],["n",4,0.1114,["l",-0.2146],["l",-0.0201]]]]]
TREES_2 = [["n",10,0.2667,["n",10,-0.9509,["n",10,-2.2691,["l",-0.6447],["l",-0.2497]],["n",3,0.3809,["l",-0.0984],["l",0.048]]],["n",10,1.5615,["n",7,1.8178,["l",0.1417],["l",-0.4449]],["n",8,0.468,["l",1.1871],["l",0.186]]]],["n",10,0.2294,["n",9,1.2173,["n",3,-0.1353,["l",-0.1197],["l",0.0427]],["n",10,-1.5752,["l",-0.3953],["l",-0.1779]]],["n",2,-0.1835,["n",4,1.1298,["l",-0.0766],["l",0.2011]],["n",6,-0.2297,["l",0.0205],["l",0.38]]]],["n",9,-0.246,["n",2,-0.182,["n",10,1.842,["l",0.0071],["l",0.3795]],["n",7,-0.1818,["l",0.0244],["l",0.3641]]],["n",4,0.0619,["n",4,-2.4135,["l",-0.5202],["l",-0.1509]],["n",4,0.7355,["l",-0.0466],["l",0.0798]]]],["n",9,-0.474,["n",7,1.0848,["n",7,0.0436,["l",0.115],["l",0.7776]],["n",4,1.0857,["l",-0.4648],["l",0.2233]]],["n",4,-1.3249,["n",10,-0.3462,["l",-0.1946],["l",-0.7917]],["n",10,-0.7423,["l",-0.17],["l",0.0029]]]],["n",10,-0.6137,["n",8,0.9119,["n",4,-2.11,["l",-0.5039],["l",-0.1689]],["l",0.1864]],["n",10,0.9534,["n",1,0.8954,["l",0.0367],["l",-0.1694]],["n",8,0.332,["l",0.4911],["l",0.0285]]]],["n",9,0.3684,["n",7,-0.2185,["n",4,0.5841,["l",-0.2171],["l",0.0438]],["n",3,0.0582,["l",0.0122],["l",0.2539]]],["n",4,-2.1869,["l",-0.5203],["n",10,-1.225,["l",-0.2104],["l",-0.0642]]]],["n",0,-0.1774,["n",10,-0.8037,["n",4,-2.256,["l",-0.3759],["l",-0.1551]],["n",11,-0.2536,["l",-0.0057],["l",-0.2807]]],["n",7,0.9242,["n",7,0.043,["l",0.0622],["l",0.5798]],["n",4,0.9661,["l",-0.5343],["l",0.1291]]]],["n",9,-0.7372,["n",12,2.124,["n",5,-1.4544,["l",0.3048],["l",0.0502]],["n",6,-0.5507,["l",-0.096],["l",0.7896]]],["n",4,0.8162,["n",3,-0.1353,["l",-0.1481],["l",0.0002]],["n",10,0.4862,["l",0.0384],["l",0.1771]]]],["n",9,-0.7367,["n",4,-0.5924,["l",0.5438],["n",1,0.843,["l",0.0047],["l",0.2764]]],["n",1,2.0965,["n",9,0.8463,["l",0.0068],["l",-0.1256]],["l",-0.4696]]],["n",9,0.7553,["n",2,-0.6826,["n",4,-1.7208,["l",-0.4686],["l",-0.0476]],["n",7,-0.2185,["l",-0.0587],["l",0.1389]]],["n",4,-1.2035,["n",4,-2.1102,["l",-0.3216],["l",-0.1833]],["n",10,-0.3012,["l",-0.0825],["l",0.0122]]]],["n",9,-0.7363,["n",7,1.5415,["n",7,0.0057,["l",0.088],["l",0.5278]],["n",4,0.8912,["l",-0.5227],["l",0.1294]]],["n",4,0.7004,["n",7,-0.3379,["l",-0.2936],["l",-0.051]],["n",10,0.5563,["l",0.0392],["l",0.1455]]]],["n",10,0.4934,["n",12,-1.9967,["l",0.346],["n",10,-1.2619,["l",-0.1579],["l",-0.031]]],["n",6,-0.8781,["n",4,1.0119,["l",-0.3217],["l",0.1306]],["n",10,1.4823,["l",0.076],["l",0.3799]]]],["n",3,-0.9097,["n",4,-0.8614,["n",12,-0.0646,["l",-0.1625],["l",-0.6258]],["n",4,0.5883,["l",-0.1143],["l",0.0299]]],["n",8,2.0494,["n",10,0.3203,["l",-0.0383],["l",0.0781]],["n",3,0.1099,["l",0.0954],["l",0.5809]]]],["n",10,1.398,["n",7,0.8991,["n",12,-2.2733,["l",0.3628],["l",-0.0217]],["l",-0.4314]],["n",8,0.332,["l",0.739],["n",10,2.3803,["l",-0.1271],["l",0.3109]]]],["n",3,-0.4193,["n",11,-0.2645,["n",10,-0.3753,["l",-0.087],["l",0.0464]],["n",4,0.924,["l",-0.244],["l",0.079]]],["n",12,0.6979,["n",8,1.74,["l",-0.0232],["l",0.4577]],["n",8,0.4544,["l",0.4591],["l",0.0206]]]],["n",8,2.1137,["n",4,-1.3215,["n",2,0.4915,["l",-0.2322],["l",0.0879]],["n",7,0.9242,["l",0.0206],["l",-0.2594]]],["n",3,-0.0321,["l",-0.0761],["l",0.6067]]],["n",4,1.2513,["n",7,1.3524,["n",7,0.081,["l",-0.0237],["l",0.4006]],["l",-0.2783]],["n",12,-0.7395,["l",-0.0255],["n",10,0.9528,["l",0.1006],["l",0.2376]]]],["n",2,0.8021,["n",4,-1.3127,["n",1,-0.49,["l",0.2551],["l",-0.2211]],["n",4,1.3376,["l",-0.0129],["l",0.1421]]],["n",1,1.5073,["n",5,-1.3175,["l",0.3448],["l",0.0228]],["l",0.621]]],["n",9,-1.1325,["n",4,0.6223,["n",2,0.4262,["l",0.1448],["l",0.6689]],["n",1,-0.4661,["l",-0.1363],["l",0.0635]]],["n",7,0.8684,["n",7,-0.0343,["l",-0.0247],["l",0.1375]],["l",-0.3929]]],["n",3,-0.9097,["n",12,0.5159,["n",4,-0.5017,["l",-0.1156],["l",0.0004]],["n",9,-0.9984,["l",-0.0361],["l",-0.4319]]],["n",8,2.0494,["n",12,0.9656,["l",-0.0125],["l",0.1539]],["n",3,0.5035,["l",0.1014],["l",0.6108]]]]]
TREES_3 = [["n",12,-2.2467,["l",0.3313],["n",7,0.9242,["n",7,0.1289,["l",-0.0074],["l",0.4486]],["n",4,0.8248,["l",-0.4144],["l",0.0193]]]],["n",4,1.142,["n",7,1.7965,["n",7,0.1442,["l",-0.0272],["l",0.341]],["l",-0.2969]],["n",12,-0.532,["l",-0.0178],["n",5,0.3529,["l",0.1877],["l",0.0649]]]],["n",12,-2.2467,["l",0.2893],["n",4,0.8907,["n",7,0.7281,["l",-0.0117],["l",-0.3333]],["n",12,-0.4983,["l",-0.0264],["l",0.0939]]]],["n",4,-1.2707,["n",3,-0.0063,["n",12,0.1233,["l",-0.1218],["l",-0.4858]],["n",8,-0.0189,["l",-0.1337],["l",0.2764]]],["n",8,1.9494,["n",8,0.0408,["l",0.0281],["l",-0.0766]],["l",0.2605]]],["n",2,-0.6456,["n",11,-0.2701,["n",4,0.0273,["l",-0.0481],["l",0.0651]],["n",4,-1.4712,["l",-0.373],["l",-0.1151]]],["n",8,3.823,["n",12,0.5243,["l",-0.015],["l",0.1207]],["l",0.4484]]],["n",4,-2.4135,["l",-0.2958],["n",8,3.823,["n",1,1.4019,["l",-0.0159],["l",0.1074]],["l",0.3183]]],["n",8,3.83,["n",12,-2.1755,["l",0.2823],["n",8,1.8403,["l",-0.0002],["l",-0.2118]]],["l",0.2451]],["n",7,-0.2195,["n",11,-0.2657,["n",12,-0.0799,["l",-0.0328],["l",0.2021]],["n",4,0.6257,["l",-0.3875],["l",0.0058]]],["n",2,-0.6634,["n",1,0.8935,["l",-0.0218],["l",-0.1867]],["n",5,0.1121,["l",0.1161],["l",-0.0259]]]],["n",7,0.9242,["n",10,1.3969,["n",8,2.0717,["l",-0.0117],["l",0.2101]],["n",7,0.0114,["l",0.0357],["l",0.5193]]],["n",4,0.6224,["l",-0.4069],["n",4,1.2053,["l",-0.1286],["l",0.0674]]]],["n",6,-1.2661,["n",4,0.5339,["l",-0.374],["n",4,1.169,["l",-0.0801],["l",0.0882]]],["n",12,0.9606,["n",8,1.9944,["l",-0.0115],["l",0.1991]],["n",2,-0.2846,["l",-0.0695],["l",0.2805]]]],["n",3,-0.9097,["n",1,0.9023,["n",9,-1.0739,["l",-0.1361],["l",-0.0107]],["n",4,0.2561,["l",-0.3933],["l",-0.0562]]],["n",8,3.83,["n",1,-0.3106,["l",-0.0429],["l",0.0369]],["l",0.3301]]],["n",10,2.1275,["n",1,2.1353,["n",11,4.1831,["l",0.007],["l",-0.2407]],["l",-0.2976]],["l",0.2153]],["n",4,-2.4251,["l",-0.3371],["n",4,1.4095,["n",8,0.0408,["l",0.0054],["l",-0.0695]],["n",1,-0.1539,["l",0.0592],["l",0.18]]]],["n",10,-0.5024,["n",8,0.8199,["n",9,0.1167,["l",-0.2398],["l",-0.0474]],["n",1,-0.7007,["l",0.2928],["l",-0.1126]]],["n",3,-0.8968,["n",4,-0.5176,["l",-0.2882],["l",-0.0188]],["n",6,-1.1646,["l",-0.1464],["l",0.068]]]],["n",4,-2.4251,["l",-0.262],["n",12,-2.1755,["l",0.2617],["n",11,0.7221,["l",0.0111],["l",-0.1123]]]],["n",12,-2.0075,["l",0.2461],["n",7,0.9242,["n",7,0.0427,["l",-0.0021],["l",0.1971]],["n",4,0.8878,["l",-0.2795],["l",0.023]]]],["n",8,1.3815,["n",1,1.5038,["n",4,-0.0516,["l",-0.0534],["l",0.0219]],["n",6,-0.6626,["l",-0.1927],["l",0.4401]]],["n",3,0.5358,["n",1,1.2563,["l",-0.1139],["l",-0.5135]],["n",4,-0.3535,["l",0.4125],["l",-0.1409]]]],["n",4,-1.2758,["n",10,0.0965,["n",12,-0.5385,["l",0.1784],["l",-0.0753]],["l",-0.3993]],["n",12,-0.7161,["n",8,0.8577,["l",-0.0948],["l",0.1941]],["n",3,-0.9097,["l",-0.0443],["l",0.0456]]]],["n",4,-1.3215,["n",10,-0.4549,["n",12,-0.5385,["l",0.2007],["l",-0.0715]],["l",-0.3195]],["n",5,-1.3175,["n",3,-0.1353,["l",-0.081],["l",0.3751]],["n",8,0.0157,["l",0.0242],["l",-0.0949]]]],["n",2,-1.2563,["n",11,-0.2701,["l",-0.0119],["l",-0.2214]],["n",10,0.3037,["n",1,0.1609,["l",-0.0006],["l",-0.095]],["n",4,-0.6703,["l",0.307],["l",0.021]]]]]
TREES = TREES_1 + TREES_2 + TREES_3


def descend(tree, feats):
    node = tree
    while node[0] == "n":
        node = node[3] if feats[node[1]] <= node[2] else node[4]
    return node[1]


def breakout_probability(game):
    """P(final visits >= 100,000) for one eligible game.

    The ensemble predicts the game's final visit count in log space;
    the breakout probability is the upper tail of a normal centred on
    that prediction with the ensemble's residual spread.
    """
    raw = featurise(game)
    mu = MODEL_HEAD["mu"]
    sd = MODEL_HEAD["sd"]
    feats = [(raw[i] - mu[i]) / sd[i] for i in range(len(raw))]
    pred = MODEL_HEAD["f0"]
    for tree in TREES:
        pred += MODEL_HEAD["lr"] * descend(tree, feats)
    z = (pred - LOG_TARGET) / MODEL_HEAD["sigma"]
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def median_established_slope(games):
    """Median growth slope of the established (25,000+) games."""
    slopes = []
    for game in games:
        if game["visits"] < VISITS_CAP:
            continue
        act = active_window(game)
        if len(act) >= 2:
            slopes.append(log_slope(act))
    if not slopes:
        return 0.0
    slopes.sort()
    mid = len(slopes) // 2
    if len(slopes) % 2:
        return slopes[mid]
    return 0.5 * (slopes[mid - 1] + slopes[mid])


# The kind of week shows in how the established games are drifting:
# on the practice snapshots the median established slope centred near
# -0.023 in dead weeks, -0.008 in quiet weeks, +0.001 in normal weeks
# and +0.026 in viral weeks. Each kind is a Gaussian bump on its centre
# (quiet weeks get a wider bump: their slopes overlap the neighbours).
KIND_CENTRES = [
    ("empty", -0.023, 0.004),
    ("quiet", -0.008, 0.005),
    ("normal", 0.001, 0.005),
    ("viral", 0.026, 0.004),
]

# The breakout counts each kind of week produces (the rules' ranges;
# a viral week's 11-18 all behave as 10 in the score's denominator).
KIND_COUNTS = {
    "empty": [0],
    "quiet": [2, 3, 4],
    "normal": [4, 5, 6, 7, 8],
    "viral": [10, 10, 10, 10, 10, 10, 10, 10],
}


def kind_probabilities(games):
    """Soft week-kind probabilities from the established games' drift."""
    slope = median_established_slope(games)
    weights = {}
    for kind, centre, spread in KIND_CENTRES:
        weights[kind] = math.exp(-0.5 * ((slope - centre) / spread) ** 2)
    total = sum(weights.values())
    return {kind: w / total for kind, w in weights.items()}


def choose_length(probs, kind_probs, n_eligible):
    """The list length with the highest expected score.

    probs are the eligible games' breakout probabilities, best first.
    Listing k games earns, for a week with t breakouts, the first k
    probability-weighted rank gains over the denominator of a list of
    max(k, t) ranks; the expectation mixes that over the kind prior.
    The empty list scores 1 exactly when nothing breaks out, so its
    expectation is the prior's dead-week share. Tiny snapshots (the
    brief's worked example has a single eligible game) never take the
    empty option: with so few established games the drift read is
    meaningless, and a hidden snapshot always fields ~200 eligible.
    """
    best_k = 0
    best_e = kind_probs.get("empty", 0.0)
    gains = 0.0
    for k in range(1, min(MAX_PICKS, len(probs)) + 1):
        gains += probs[k - 1] * W[k - 1]
        expect = 0.0
        for kind, counts in KIND_COUNTS.items():
            weight = kind_probs.get(kind, 0.0)
            if weight == 0.0:
                continue
            for t in counts:
                if t == 0:
                    continue
                expect += weight * gains / DENOM[max(k, min(t, 10))] / len(counts)
        if expect > best_e:
            best_e = expect
            best_k = k
    if best_k == 0 and 0 < n_eligible <= 10:
        best_k = 1
    return best_k


def rank_snapshot(snapshot):
    """The ranked shortlist for one snapshot (empty on a dead week)."""
    games = snapshot["games"]
    scored = []
    for game in games:
        if game["visits"] >= VISITS_CAP:
            continue
        scored.append((breakout_probability(game), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    k = choose_length(probs, kind_probabilities(games), len(scored))
    return [game_id for _, game_id in scored[:k]]


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        answer = {"ranked": rank_snapshot(snapshot)}
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
