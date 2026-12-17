"""Can the quality of a query predict if the matching will succeed? (Logistic Regression)
Train on the validation group (60 people), test once on the test group (140 people). No person is in both groups.
Features: contrast, variance, ridge strength (measured on the damaged query, before enhancement). Hard level (the only level with these files).
Label: Rank-1 correct (1) or wrong (0), for each method. Bootstrap 95% CI (1000 resamples, seed 0).

Usage:  python quality_classifier.py <results folder of the Hard run with segmentation>
Example: python quality_classifier.py /content/out_seg
"""
import sys
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else '/content/out_seg'; F = ['contrast', 'variance', 'ridge']
q = pd.read_csv(f'{R}/feat/original/quality.csv').set_index('id')
rng = np.random.RandomState(0); rows = []; curves = {}
for m, name, c in [('original', 'Original', '#9AA5B1'), ('bilat_clahe', 'Bilateral + CLAHE', '#1B365D')]:
    va = pd.read_csv(f'{R}/res/{m}_hard_val.csv').set_index('qi'); te = pd.read_csv(f'{R}/res/{m}_hard_test.csv').set_index('qi')
    Xv, yv = q.loc[va.index, F].values, va.correct.astype(int).values; Xt, yt = q.loc[te.index, F].values, te.correct.astype(int).values
    sc = StandardScaler().fit(Xv); clf = LogisticRegression(max_iter=1000).fit(sc.transform(Xv), yv)
    p = clf.predict_proba(sc.transform(Xt))[:, 1]; pred = (p > 0.5).astype(int)
    auc = roc_auc_score(yt, p); acc = (pred == yt).mean(); maj = max(yt.mean(), 1 - yt.mean())
    A = []; C = []
    for _ in range(1000):
        i = rng.randint(0, len(yt), len(yt))
        if len(set(yt[i])) < 2: continue
        A.append(roc_auc_score(yt[i], p[i])); C.append((pred[i] == yt[i]).mean())
    rows.append(dict(method=name, train_n=len(yv), test_n=len(yt), AUC=round(auc, 3), AUC_lo=round(np.percentile(A, 2.5), 3), AUC_hi=round(np.percentile(A, 97.5), 3),
                     accuracy=round(100 * acc, 1), acc_lo=round(100 * np.percentile(C, 2.5), 1), acc_hi=round(100 * np.percentile(C, 97.5), 1), always_majority=round(100 * maj, 1)))
    curves[name] = (roc_curve(yt, p), auc, c)
df = pd.DataFrame(rows); print(df.to_string()); df.to_csv('quality_classifier.csv', index=False)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(5.6, 5.0))
for name, ((fpr, tpr, _), auc, c) in curves.items(): ax.plot(fpr, tpr, color=c, lw=2.2, label=f'{name} (AUC {auc:.2f})')
ax.plot([0, 1], [0, 1], color='#999', ls='--', lw=1, label='No skill (AUC 0.50)')
ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate'); ax.grid(True, color='#E5E5E5'); ax.set_axisbelow(True); ax.legend(frameon=False, loc='lower right')
ax.set_title('Predicting if Rank-1 will be correct from query quality\n(Hard level, test group, 2,400 queries)', fontsize=10.5)
fig.tight_layout(); fig.savefig('quality_classifier_roc.png', dpi=170)
