"""Summary of the extra LIGHT-degradation protocol (test split, run once).

Reads <out>/res/<method>_hard_test.csv written by run_all.py (the 'hard' slot holds the degraded queries;
with --deg-scale 0.5 they are the light version). Prints Rank-1, Wilson 95% CI and exact McNemar between methods.
Optionally compares with the Hard (scale 1.0) run on the SAME queries.

Usage:
  python light_summary.py --out /content/out_light [--hard-out /content/out_seg]
"""
import argparse, math, os
import pandas as pd


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - w) / d, (c + w) / d


def mcnemar(b, c):                      # exact two-sided McNemar
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(out, m):
    f = f'{out}/res/{m}_hard_test.csv'
    return pd.read_csv(f).set_index('qi')['correct'].astype(int) if os.path.exists(f) else None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--hard-out', default=None, help='run folder of the Hard (scale 1.0) run, to compare on the same queries')
    ap.add_argument('--methods', nargs='+', default=['original', 'bilat_clahe'])
    a = ap.parse_args()
    R = {m: load(a.out, m) for m in a.methods}
    R = {m: r for m, r in R.items() if r is not None}
    if not R:
        raise SystemExit('no <method>_hard_test.csv found in ' + a.out + '/res (matching not finished?)')
    print('| Method | n | Rank-1 (%) | 95% CI |\n|---|---|---|---|')
    for m, r in R.items():
        lo, hi = wilson(int(r.sum()), len(r))
        print(f'| {m} | {len(r)} | {100 * r.mean():.1f} | {100 * lo:.1f}-{100 * hi:.1f} |')
    ms = list(R)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            x, y = R[ms[i]], R[ms[j]]
            idx = x.index.intersection(y.index)
            b = int(((x[idx] == 1) & (y[idx] == 0)).sum()); c = int(((x[idx] == 0) & (y[idx] == 1)).sum())
            print(f'- {ms[i]} right/{ms[j]} wrong = {b}, {ms[i]} wrong/{ms[j]} right = {c}, exact McNemar p = {mcnemar(b, c):.4f}')
    if a.hard_out:
        print('\nSame queries at full Hard severity (x1.0):\n| Method | n common | Light (%) | Hard (%) |\n|---|---|---|---|')
        for m, r in R.items():
            h = load(a.hard_out, m)
            if h is None:
                continue
            idx = r.index.intersection(h.index)
            print(f'| {m} | {len(idx)} | {100 * r[idx].mean():.1f} | {100 * h[idx].mean():.1f} |')
