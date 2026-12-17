"""Orientation (ridge-flow) error of each enhancement method against the CLEAN fingerprint.
Rule fixed BEFORE running (descriptive analysis, not used to select a method):
  - queries: the same ones as the Light test run (ids taken from the first available out_light/res/*_hard_test.csv, first --n, default 1200)
  - reference: orientation field of the CLEAN query (same preprocessing, no degradation, no enhancement), block 9
  - tested: orientation field of the ENHANCED degraded query, block 9
  - error per pixel = angle between the two ridge directions, in degrees, 0-90 (direction has no sign)
  - region: inside both ROI masks; each pixel weighted by the clean coherence (no threshold chosen)
  - per query: weighted mean error. Per method: mean over queries with a 95% bootstrap interval (2000 resamples, seed 0)
  - also: mean error for correctly vs wrongly matched queries (from the saved Rank-1 files, when they exist)
Usage:  python angular_error.py --data /content/data --out <drive>/out_light --meta <drive>/results_seg/meta.csv --code /content/code [--limit 20]
"""
import argparse, os, sys
import numpy as np


def angle_error_deg(th_ref, th_test):
    """Smallest angle between two orientations (period pi), in degrees, 0..90."""
    d = np.abs(np.angle(np.exp(2j * (th_ref - th_test)))) / 2.0
    return np.degrees(d)


def weighted_error(th_ref, coh_ref, th_test, roi):
    w = coh_ref * roi
    s = w.sum()
    if roi.sum() < 50 or s <= 1e-6:
        return np.nan
    return float((angle_error_deg(th_ref, th_test) * w).sum() / s)


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    rng = np.random.RandomState(seed)
    m = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/content/data'); ap.add_argument('--out', default='/content/out_light')
    ap.add_argument('--code', default='/content/code'); ap.add_argument('--deg-scale', default='0.5')
    ap.add_argument('--meta', default='', help='path to meta.csv (default: <out>/meta.csv)')
    ap.add_argument('--n', type=int, default=1200); ap.add_argument('--limit', type=int, default=0, help='smoke test: use only this many queries')
    ap.add_argument('--methods', nargs='+', default=['original', 'clahe', 'gabor', 'bilat_clahe', 'median_clahe', 'bp_clahe'])
    a = ap.parse_args()
    root = a.data
    for c in [a.data, os.path.join(a.data, 'SOCOFing')]:
        if os.path.isdir(os.path.join(c, 'Real')) and os.path.isdir(os.path.join(c, 'Altered')):
            root = c
    os.environ.update(FP_DATA=root, FP_OUT=a.out, FP_SEG='1', FP_DEGSCALE=str(a.deg_scale))
    sys.path.insert(0, a.code)
    import pandas as pd
    import lib
    OFF = 10_000_000
    meta = pd.read_csv(a.meta or f'{a.out}/meta.csv', keep_default_na=False)
    R = {}
    for m in a.methods:
        f = f'{a.out}/res/{m}_hard_test.csv'
        if os.path.exists(f):
            R[m] = pd.read_csv(f).set_index('qi')['correct'].astype(int)
    skipped = [m for m in a.methods if m not in lib.ENHANCERS]
    if skipped:
        print('NOTE: skipped (not defined in this lib.py):', skipped)
    ms = [m for m in a.methods if m in lib.ENHANCERS]
    if not R:
        sys.exit('no res/*_hard_test.csv found: cannot know which queries the Light run used')
    ids = sorted(next(iter(R.values())).index)[:a.n]
    missing = [i for i in ids if (i - OFF) not in meta.index]
    if missing:
        sys.exit(f'{len(missing)} query ids are not in this meta.csv (e.g. {missing[:3]}): wrong meta file')
    if a.limit:
        ids = ids[:a.limit]
    print('queries:', len(ids), 'methods:', ms)
    rows = []
    for k, i in enumerate(ids):
        r = meta.loc[i - OFF]
        path = os.path.join(root, r['rel'])
        _, _, pc, rc = lib.preprocess(path, None)          # clean reference
        _, _, pd_, rd = lib.preprocess(path, i)            # degraded query
        th_c, coh_c = lib.orientation_field(pc, 9)
        roi = rc & rd
        for m in ms:
            e = lib.ENHANCERS[m](pd_, rd)
            th_e, _ = lib.orientation_field(e, 9)
            rows.append(dict(qi=i, method=m, err=weighted_error(th_c, coh_c, th_e, roi), correct=int(R[m].get(i, -1)) if m in R else -1))
        if (k + 1) % 100 == 0:
            print(k + 1, '/', len(ids), flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(f'{a.out}/angular', exist_ok=True)
    df.to_csv(f'{a.out}/angular/angular_error_per_query.csv', index=False)
    out = []
    for m in ms:
        d = df[df.method == m]
        mean, lo, hi = boot_ci(d.err.values)
        ok, bad = (d[d.correct == 1].err.mean(), d[d.correct == 0].err.mean()) if (d.correct >= 0).any() else (np.nan, np.nan)
        out.append(dict(method=m, n=int(d.err.notna().sum()), mean_err_deg=round(mean, 2), ci_low=round(lo, 2), ci_high=round(hi, 2),
                        err_correct=round(ok, 2), err_wrong=round(bad, 2), rank1=(round(100 * (d.correct == 1).mean(), 1) if (d.correct >= 0).any() else np.nan)))
    S = pd.DataFrame(out)
    S.to_csv(f'{a.out}/angular/angular_error_summary.csv', index=False)
    print(S.to_string(index=False))


if __name__ == '__main__':
    main()
