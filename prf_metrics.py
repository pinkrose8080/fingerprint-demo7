"""Precision, Recall and F1 for the fingerprint identification task.

Reads <out>/minu_res/<method>_<proto>_<split>.csv written by minutiae_match.py run.
Each row = one query: qbase (true finger), cand (top-10 SIFT candidates), sift (RANSAC inliers of each candidate).
Predicted finger = the candidate with the most inliers (the same rule as Rank-1 in the report).

Reported per method:
  - Rank-1 (= micro Precision = micro Recall = micro F1, because every query gets exactly one answer)
  - macro Precision, Recall, F1: computed per finger identity, then averaged (zero_division = 0)
  - weighted F1: the same, weighted by the number of queries of each finger

Usage (Colab):
  python prf_metrics.py --out /content/out_seg --proto hard --split test
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support

METHODS = ['original', 'clahe', 'gabor', 'bilat_clahe']

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--proto', default='hard')
ap.add_argument('--split', default='test')
ap.add_argument('--methods', nargs='+', default=METHODS)
ap.add_argument('--limit', type=int, default=0, help='use the files made with minutiae_match.py run --limit N')
a = ap.parse_args()
sfx = f'_lim{a.limit}' if a.limit else ''

SCORES = {}
print('| Method | n queries | Rank-1 (= micro P/R/F1) | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |')
print('|---|---|---|---|---|---|---|')
found = False
for m in a.methods:
    f = f'{a.out}/minu_res/{m}_{a.proto}_{a.split}{sfx}.csv'
    if not os.path.exists(f):
        print(f'| {m} | file not found | | | | | |')
        continue
    found = True
    df = pd.read_csv(f)
    y_true, y_pred, y_score = [], [], []
    for r in df.itertuples():
        cand = str(r.cand).split(';')
        sift = np.array([int(x) for x in str(r.sift).split(';')])
        y_true.append(r.qbase)
        y_pred.append(cand[int(np.argmax(sift))])
        y_score.append(int(sift.max()))
    SCORES[m] = (np.array([t == p for t, p in zip(y_true, y_pred)]), np.array(y_score))
    labels = sorted(set(y_true))
    acc = np.mean([t == p for t, p in zip(y_true, y_pred)])
    P, R, F, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    _, _, Fw, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    print(f'| {m} | {len(df)} | {100 * acc:.1f} | {100 * P:.1f} | {100 * R:.1f} | {100 * F:.1f} | {100 * Fw:.1f} |')
if SCORES:
    print('\nAccept/reject decision: the best answer of a query is accepted when its inlier score >= threshold.')
    print('Precision = correct accepted / accepted.  Recall = correct accepted / all queries.  Thresholds are fixed in advance (not tuned).')
    print('| Method | Threshold | Accepted (%) | Precision (%) | Recall (%) | F1 (%) |')
    print('|---|---|---|---|---|---|')
    for m, (ok, sc) in SCORES.items():
        for thr in [4, 6, 8, 10, 15, 20]:
            acc = sc >= thr
            tp = int((acc & ok).sum())
            P = tp / acc.sum() if acc.sum() else float('nan')
            R = tp / len(ok)
            F = 2 * P * R / (P + R) if acc.sum() and (P + R) > 0 else float('nan')
            print(f'| {m} | {thr} | {100 * acc.mean():.1f} | {100 * P:.1f} | {100 * R:.1f} | {100 * F:.1f} |')
if not found:
    print('\nNo minu_res files found. Run minutiae_match.py run first (see its usage line).')
