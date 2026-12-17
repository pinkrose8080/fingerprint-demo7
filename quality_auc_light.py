"""Secondary analysis (declared before the run): does the quality score of a query predict whether its match is correct?

Reads <out>/res/<method>_hard_test.csv (qi, correct) and <out>/feat/original/quality.csv (id, contrast, variance, ridge, fg).
For each method: AUC of each quality measure and of a composite (mean of the within-set percentile ranks of the three measures)
for predicting a correct Rank-1, with a 95% bootstrap CI (1000 resamples, seed 0). 0.5 = no predictive value.
This is a post-result analysis, not an accuracy figure.

Usage:  python quality_auc_light.py --out /content/out_light
"""
import argparse, os
import numpy as np, pandas as pd

MEASURES = ['contrast', 'variance', 'ridge']


def auc(score, y):
    y = np.asarray(y).astype(bool); s = pd.Series(np.asarray(score, float)).rank(method='average').values
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (s[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(score, y, n=1000, seed=0):
    rng = np.random.RandomState(seed); score = np.asarray(score, float); y = np.asarray(y); v = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y)); a = auc(score[i], y[i])
        if not np.isnan(a): v.append(a)
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (np.nan, np.nan)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--methods', nargs='+', default=['original', 'clahe', 'gabor', 'bilat_clahe'])
    a = ap.parse_args()
    q = pd.read_csv(f'{a.out}/feat/original/quality.csv').set_index('id')
    print('| Method | n | Rank-1 (%) | Quality measure | AUC | 95% CI |\n|---|---|---|---|---|---|')
    for m in a.methods:
        f = f'{a.out}/res/{m}_hard_test.csv'
        if not os.path.exists(f):
            continue
        r = pd.read_csv(f).set_index('qi')['correct'].astype(int)
        Q = q.loc[r.index, MEASURES].copy()
        Q['composite'] = Q[MEASURES].rank(pct=True).mean(axis=1)       # percentile ranks within this test set (labels not used)
        for c in MEASURES + ['composite']:
            v = auc(Q[c], r); lo, hi = boot(Q[c].values, r.values)
            print(f'| {m} | {len(r)} | {100 * r.mean():.1f} | {c} | {v:.3f} | {lo:.3f}-{hi:.3f} |')
