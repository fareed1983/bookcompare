# Statistics used in notebook 04

from itertools import combinations
from math import comb

import numpy as np
from scipy import stats as st

#  * AUC: the chance that a pair from the first group scores higher than a
#    pair from the second group (ties count one half). 0.5 = no better than
#    chance, 1.0 = every pair in the first group scores higher.

def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


EXACT_LIMIT = 500_000   # largest number of group arrangements counted one by one


#  Mann-Whitney U test: is the first group really higher, or could the
#    difference be luck? AUC = U / (n1 * n2).
def mann_whitney_greater(pos, neg) -> dict:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    n1, n2 = len(pos), len(neg)
    u_obs = auc(pos, neg) * n1 * n2
    if comb(n1 + n2, n1) <= EXACT_LIMIT:
        ranks = st.rankdata(np.concatenate([pos, neg]))        # average ranks for ties
        offset = n1 * (n1 + 1) / 2
        count = total = 0
        for chosen in combinations(range(n1 + n2), n1):
            total += 1
            if ranks[list(chosen)].sum() - offset >= u_obs - 1e-9:
                count += 1
        p, method = count / total, "exact"
    else:
        p = float(st.mannwhitneyu(pos, neg, alternative="greater", method="asymptotic").pvalue)
        method = "normal approximation"
    return {"n1": n1, "n2": n2, "U": float(u_obs), "AUC": float(u_obs / (n1 * n2)),
            "p": float(p), "method": method}


#  Spearman correlation: do scores increase as books are more related?
def spearman_greater(x, y) -> dict:
    res = st.spearmanr(x, y, alternative="greater")
    return {"n": len(x), "rho": float(res.statistic), "p": float(res.pvalue)}

 # Group books that are linked by connected components
def families(pairs: list[tuple[int, int]]) -> list[set]:

    groups: list[set] = []
    for a, b in pairs:
        hit = [g for g in groups if a in g or b in g]
        merged = {a, b}.union(*hit) if hit else {a, b}
        groups = [g for g in groups if g not in hit] + [merged]
    return groups

# Keep the lowest-scoring derived pair of each family
def weakest_pair_per_family(df, score: str, a="a", b="b"):
    fams = families(list(zip(df[a], df[b])))
    keep = []
    for fam in fams:
        sub = df[df[a].isin(fam) & df[b].isin(fam)]
        keep.append(sub.sort_values(score).index[0])
    return df.loc[keep]


def format_p(p: float) -> str:
    if p < 0.001:
        return "< .001"
    return f"{p:.3f}".lstrip("0")
