"""Visual analysis: clean query -> degraded -> enhanced (per method) with colour-coded ridge orientation and the SIFT keypoints used for matching.
Cases are drawn at random (seed 0) from two groups, so nothing is hand-picked:
  rescued : Original wrong, Bilateral+CLAHE right      failed : Bilateral+CLAHE wrong
Orientation map colour: hue = ridge direction, brightness = coherence (how consistent the ridge flow is). Black = outside the ROI.
Usage:  python visual_analysis.py --data /content/data --out /content/out_light
"""
import argparse, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='/content/data'); ap.add_argument('--out', default='/content/out_light')
ap.add_argument('--code', default='/content/code'); ap.add_argument('--deg-scale', default='0.5')
ap.add_argument('--n-each', type=int, default=4)
ap.add_argument('--methods', nargs='+', default=['original', 'clahe', 'bilat_clahe', 'bp_clahe'])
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
for m in a.methods:
    f = f'{a.out}/res/{m}_hard_test.csv'
    if os.path.exists(f):
        R[m] = pd.read_csv(f).set_index('qi')['correct'].astype(int)
ms = [m for m in a.methods if m in R]
assert 'original' in ms and 'bilat_clahe' in ms, 'need results for original and bilat_clahe'
common = R['original'].index
rescued = [i for i in common if R['original'][i] == 0 and R['bilat_clahe'][i] == 1]
failed = [i for i in common if R['bilat_clahe'][i] == 0]
print(f'rescued (Original wrong, Bilateral+CLAHE right): {len(rescued)} | failed (Bilateral+CLAHE wrong): {len(failed)}')
rng = np.random.RandomState(0)
pick = lambda L: [int(x) for x in rng.choice(L, size=min(a.n_each, len(L)), replace=False)] if len(L) else []
cases = [('rescued', i) for i in pick(rescued)] + [('failed', i) for i in pick(failed)]


def orient_rgb(img, roi):
    th, coh = lib.orientation_field(img, 9)
    hue = ((np.mod(th, np.pi) / np.pi) * 179).astype(np.uint8)
    val = np.clip(coh * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(np.stack([hue, np.full_like(hue, 255), val], -1), cv2.COLOR_HSV2RGB)
    rgb[~roi] = 0
    return rgb, (float(coh[roi].mean()) if roi.any() else 0.0)


NAMES = {'original': 'Original', 'clahe': 'CLAHE', 'gabor': 'Gabor', 'bilat_clahe': 'Bilateral+CLAHE', 'bp_clahe': 'Band-pass+CLAHE', 'bandpass': 'Band-pass'}
os.makedirs(f'{a.out}/visual', exist_ok=True)
rows = []
for k, (grp, i) in enumerate(cases):
    r = meta.loc[i - OFF]
    path = os.path.join(root, r['rel'])
    _, _, pc, rc = lib.preprocess(path, None)                    # clean query (before degradation)
    _, _, pd_, rd = lib.preprocess(path, i)                      # degraded query (same degradation as in the experiment)
    fig, ax = plt.subplots(2, 1 + len(ms), figsize=(3.0 * (1 + len(ms)), 6.4))
    rgb, coh = orient_rgb(pc, rc)
    ax[0, 0].imshow(pc, cmap='gray', vmin=0, vmax=255); ax[0, 0].set_title('Clean (before degradation)', fontsize=9)
    ax[1, 0].imshow(rgb); ax[1, 0].set_title(f'orientation, coherence {coh:.2f}', fontsize=8)
    for j, m in enumerate(ms, 1):
        e = lib.ENHANCERS[m](pd_, rd)
        pts, _ = lib.sift_features(e, rd)
        rgb, coh = orient_rgb(e, rd)
        ok = R[m][i]
        ax[0, j].imshow(e, cmap='gray', vmin=0, vmax=255)
        if len(pts):
            ax[0, j].scatter(pts[:, 0], pts[:, 1], s=3, c='red', linewidths=0)
        ax[0, j].set_title(f"{NAMES.get(m, m)}\n{'correct' if ok else 'WRONG'} | {len(pts)} keypoints", fontsize=9, color='green' if ok else 'red')
        ax[1, j].imshow(rgb); ax[1, j].set_title(f'orientation, coherence {coh:.2f}', fontsize=8)
        rows.append(dict(case=k + 1, group=grp, id=i, method=m, correct=int(ok), keypoints=len(pts), coherence=round(coh, 3)))
    for x in ax.ravel():
        x.axis('off')
    fig.suptitle(f'Case {k + 1} ({grp}): {r["rel"].split("/")[-1]}', fontsize=10)
    fig.tight_layout()
    fig.savefig(f'{a.out}/visual/case_{k + 1:02d}_{grp}.png', dpi=150)
    plt.close(fig)
T = pd.DataFrame(rows)
T.to_csv(f'{a.out}/visual/cases_summary.csv', index=False)
print(T.groupby(['group', 'method'])[['correct', 'keypoints', 'coherence']].mean().round(3).to_string())
print('saved to', f'{a.out}/visual')
