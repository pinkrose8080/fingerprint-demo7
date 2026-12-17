"""Colour-coded match evidence for randomly drawn cases (same draw as visual_analysis.py: seed 0).
For each case and method: query (degraded, enhanced) | true reference (enhanced); lines join SIFT matches that pass the ratio test (0.75).
RED = RANSAC inliers (the score used for matching), BLUE = matches rejected by RANSAC (same colour language as the orientation maps: red = consistent, blue = inconsistent). Only the TRUE reference is drawn, not the wrong one the system may have chosen.
Usage:  python match_visual.py --data /content/data --out /content/out_light
"""
import argparse, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='/content/data'); ap.add_argument('--out', default='/content/out_light')
ap.add_argument('--code', default='/content/code'); ap.add_argument('--deg-scale', default='0.5')
ap.add_argument('--n-each', type=int, default=3)
ap.add_argument('--methods', nargs='+', default=['original', 'bilat_clahe', 'bp_clahe'])
a = ap.parse_args()
root = a.data
for c in [a.data, os.path.join(a.data, 'SOCOFing')]:
    if os.path.isdir(os.path.join(c, 'Real')) and os.path.isdir(os.path.join(c, 'Altered')):
        root = c
os.environ.update(FP_DATA=root, FP_OUT=a.out, FP_SEG='1', FP_DEGSCALE=str(a.deg_scale))
sys.path.insert(0, a.code)
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import lib

OFF = 10_000_000
meta = pd.read_csv(f'{a.out}/meta.csv', keep_default_na=False)
R = {}
for m in set(a.methods) | {'original', 'bilat_clahe'}:
    f = f'{a.out}/res/{m}_hard_test.csv'
    if os.path.exists(f):
        R[m] = pd.read_csv(f).set_index('qi')['correct'].astype(int)
ms = [m for m in a.methods if m in R]
common = R['original'].index
rescued = [i for i in common if R['original'][i] == 0 and R['bilat_clahe'][i] == 1]
failed = [i for i in common if R['bilat_clahe'][i] == 0]
rng = np.random.RandomState(0)
pick = lambda L: [int(x) for x in rng.choice(L, size=min(max(a.n_each, 0), len(L)), replace=False)] if len(L) else []
# same draw order as visual_analysis.py only when --n-each matches; here we simply draw again with seed 0
cases = [('rescued', i) for i in pick(rescued)] + [('failed', i) for i in pick(failed)]
NAMES = {'original': 'Original', 'clahe': 'CLAHE', 'gabor': 'Gabor', 'bilat_clahe': 'Bilateral+CLAHE', 'bp_clahe': 'Band-pass+CLAHE', 'bandpass': 'Band-pass'}
bf = cv2.BFMatcher(cv2.NORM_L2)
os.makedirs(f'{a.out}/visual', exist_ok=True)
rows = []
for k, (grp, i) in enumerate(cases):
    r = meta.loc[i - OFF]
    ref = meta[(meta.kind == 'ref') & (meta.base == r['base'])]
    if ref.empty:
        continue
    _, _, pq, rq = lib.preprocess(os.path.join(root, r['rel']), i)
    _, _, pr, rr = lib.preprocess(os.path.join(root, ref.iloc[0]['rel']), None)
    fig, ax = plt.subplots(1, len(ms), figsize=(6.2 * len(ms), 4.0))
    ax = np.atleast_1d(ax)
    for j, m in enumerate(ms):
        eq = lib.ENHANCERS[m](pq, rq); er = lib.ENHANCERS[m](pr, rr)
        qp, qd = lib.sift_features(eq, rq); gp, gd = lib.sift_features(er, rr)
        good = []
        if len(qd) >= 2 and len(gd) >= 2:
            mm = bf.knnMatch(qd.astype(np.float32), gd.astype(np.float32), k=2)
            good = [x[0] for x in mm if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        inl = np.zeros(len(good), bool)
        if len(good) >= 3:
            src = np.float32([qp[g.queryIdx] for g in good]); dst = np.float32([gp[g.trainIdx] for g in good])
            _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if mask is not None:
                inl = mask.ravel().astype(bool)
        H = max(eq.shape[0], er.shape[0]); W = eq.shape[1]
        canvas = np.zeros((H, eq.shape[1] + er.shape[1]), np.uint8)
        canvas[:eq.shape[0], :eq.shape[1]] = eq; canvas[:er.shape[0], eq.shape[1]:] = er
        ax[j].imshow(canvas, cmap='gray', vmin=0, vmax=255)
        for g, ok in zip(good, inl):
            p1 = qp[g.queryIdx]; p2 = gp[g.trainIdx] + np.array([eq.shape[1], 0])
            ax[j].plot([p1[0], p2[0]], [p1[1], p2[1]], '-', color='#D62728' if ok else '#1F77B4', lw=0.9 if ok else 0.4, alpha=0.9 if ok else 0.45)
        ok_sys = R[m][i] if m in R else -1
        ax[j].set_title(f"{NAMES.get(m, m)}: {int(inl.sum())} inliers / {len(good)} matches\nsystem result: {'correct' if ok_sys == 1 else 'WRONG'}", fontsize=9, color='#D62728' if ok_sys == 1 else '#1F77B4')
        ax[j].axis('off')
        rows.append(dict(case=k + 1, group=grp, id=i, method=m, inliers=int(inl.sum()), ratio_matches=len(good), system_correct=int(ok_sys)))
    fig.suptitle(f'Case {k + 1} ({grp}): query {r["rel"].split("/")[-1]}  vs its TRUE reference', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{a.out}/visual/match_{k + 1:02d}_{grp}.png', dpi=140); plt.close(fig)
T = pd.DataFrame(rows); T.to_csv(f'{a.out}/visual/match_summary.csv', index=False)
print(T.groupby(['group', 'method'])[['inliers', 'ratio_matches', 'system_correct']].mean().round(2).to_string())
print('saved to', f'{a.out}/visual')
