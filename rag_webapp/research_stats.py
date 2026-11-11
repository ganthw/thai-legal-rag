"""
Statistics for the admin report of the research ratings (db.compare_ratings):
each comparison run scored 0-5 per card by one rater. Stdlib only (the
server has no scipy).

    summarize(ratings, keys) -> {n, per_card, best, pairs, friedman}

- per_card: n, mean, sd (sample), median, 95% CI of the mean (t), the 0-5
  distribution;
- best: in how many runs each card had the top score (ties counted for every
  card that shares it) and in how many it was top alone;
- pairs: every pair of cards on the same runs -- mean difference, and how
  often the first scored higher / the same / lower;
- friedman: the Friedman test (do the cards' scores differ across the same
  runs?) with mid-ranks for ties and the tie correction, p from chi-square
  with k-1 degrees of freedom.
"""
import math
import statistics

SCORE_LEVELS = range(0, 6)

# two-sided 95% t critical values (scipy.stats.t.ppf(0.975, df)); between the
# listed df linear, past 1000 the normal 1.95996
_T95 = {
    1: 12.70620, 2: 4.30265, 3: 3.18245, 4: 2.77645, 5: 2.57058, 6: 2.44691, 7: 2.36462, 8: 2.30600,
    9: 2.26216, 10: 2.22814, 11: 2.20099, 12: 2.17881, 13: 2.16037, 14: 2.14479, 15: 2.13145, 16: 2.11991,
    17: 2.10982, 18: 2.10092, 19: 2.09302, 20: 2.08596, 21: 2.07961, 22: 2.07387, 23: 2.06866, 24: 2.06390,
    25: 2.05954, 26: 2.05553, 27: 2.05183, 28: 2.04841, 29: 2.04523, 30: 2.04227, 40: 2.02108, 50: 2.00856,
    60: 2.00030, 80: 1.99006, 100: 1.98397, 120: 1.97993, 150: 1.97591, 200: 1.97190, 300: 1.96790, 500: 1.96472,
    1000: 1.96234,
}


def t95(df):
    if df <= 0:
        return None
    if df in _T95:
        return _T95[df]
    known = sorted(_T95)
    if df > known[-1]:
        return 1.95996
    hi = next(k for k in known if k > df)
    lo = max(k for k in known if k < df)
    return _T95[lo] + (_T95[hi] - _T95[lo]) * (df - lo) / (hi - lo)


def _card_stats(values):
    n = len(values)
    out = {"n": n, "mean": None, "sd": None, "median": None, "ci95": None,
           "distribution": {str(s): values.count(s) for s in SCORE_LEVELS}}
    if not n:
        return out
    mean = statistics.fmean(values)
    out.update(mean=mean, median=statistics.median(values))
    if n > 1:
        sd = statistics.stdev(values)
        half = t95(n - 1) * sd / math.sqrt(n)
        out.update(sd=sd, ci95=[mean - half, mean + half])
    return out


def _midranks(row):
    """Ranks 1..k of the values in row, ties sharing their average rank."""
    order = sorted(range(len(row)), key=lambda i: row[i])
    ranks = [0.0] * len(row)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and row[order[j + 1]] == row[order[i]]:
            j += 1
        for m in range(i, j + 1):
            ranks[order[m]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def chi2_sf(x, df):
    """P(X >= x) for chi-square with df degrees of freedom (x >= 0)."""
    if x <= 0:
        return 1.0
    half = x / 2
    if df % 2 == 0:  # closed form: e^-h * sum h^i/i!
        term = total = 1.0
        for i in range(1, df // 2):
            term *= half / i
            total += term
        return math.exp(-half) * total
    # odd df: erfc plus the series from df = 1 upward
    total = math.erfc(math.sqrt(half))
    term = math.sqrt(half) * math.exp(-half) * 2 / math.sqrt(math.pi)
    for i in range(1, (df + 1) // 2):
        total += term
        term *= half / (i + 0.5)
    return min(1.0, total)


def friedman(rows):
    """rows: [[score per card]] for the same runs. {statistic, df, p, n,
    mean_ranks} -- None when there are fewer than 2 runs or no variation."""
    n = len(rows)
    if n < 2:
        return None
    k = len(rows[0])
    ranked = [_midranks(r) for r in rows]
    rank_sums = [sum(r[j] for r in ranked) for j in range(k)]
    expected = n * (k + 1) / 2
    numerator = (k - 1) * sum((rs - expected) ** 2 for rs in rank_sums)
    denominator = sum(v * v for r in ranked for v in r) - n * k * (k + 1) ** 2 / 4
    if denominator <= 0:  # every run gave every card the same score
        return None
    stat = numerator / denominator
    return {"statistic": stat, "df": k - 1, "p": chi2_sf(stat, k - 1), "n": n,
            "mean_ranks": [rs / n for rs in rank_sums]}


def summarize(ratings, keys):
    """ratings: [{scores: {key: 0-5}}]; keys: the cards in display order."""
    rows = [[r["scores"][k] for k in keys] for r in ratings]
    per_card = {k: _card_stats([row[j] for row in rows]) for j, k in enumerate(keys)}
    best = {k: {"top": 0, "top_alone": 0} for k in keys}
    for row in rows:
        top = max(row)
        winners = [keys[j] for j, v in enumerate(row) if v == top]
        for w in winners:
            best[w]["top"] += 1
        if len(winners) == 1:
            best[winners[0]]["top_alone"] += 1
    pairs = []
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            diffs = [row[a] - row[b] for row in rows]
            pairs.append({"a": keys[a], "b": keys[b],
                          "mean_diff": statistics.fmean(diffs) if diffs else None,
                          "a_higher": sum(d > 0 for d in diffs), "same": sum(d == 0 for d in diffs),
                          "b_higher": sum(d < 0 for d in diffs)})
    fr = friedman(rows)
    if fr:
        fr["mean_ranks"] = dict(zip(keys, fr["mean_ranks"]))
    return {"n": len(rows), "per_card": per_card, "best": best, "pairs": pairs, "friedman": fr}
