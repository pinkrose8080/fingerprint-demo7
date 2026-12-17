#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py  -  Quality-guided selection of fingerprint enhancement (SOCOFing)

One resumable pipeline:  split -> extract -> match -> analyze
  split   : choose the first N subjects, split BY SUBJECT (30% validation / 70% test), fixed query samples
  extract : preprocess + segmentation + enhancement (Original / CLAHE / Gabor / Bilateral+CLAHE) + SIFT (+ quality) -> shards
  match   : SIFT ratio test + RANSAC, Rank-1 (chunks of 100 queries)
  analyze : tables, Wilson CI, McNemar, quality levels, E4 rule (learned on validation only), figures

Everything is checkpointed in --out, so you can stop it (Colab disconnect, --budget) and run the SAME command again.

Examples
  python run_all.py --data /content/SOCOFing --out /content/drive/MyDrive/fp_out --n 200
  python run_all.py --data ... --out ..._noseg --n 200 --no-seg          # ablation without segmentation
  python run_all.py --data ... --out ... --steps analyze --compare ..._noseg
  python run_all.py --data ... --out /tmp/demo --n 10 --val-hard 40 --test-hard 60 --val-std 20 --test-std 30   # tiny demo
"""
import os, sys, json, time, math, argparse, hashlib
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OFF = 10_000_000                  # id offset of the DEGRADED (hard-protocol) copy of a query
SHARD, CH = 500, 100              # images per extraction shard / queries per matching chunk
METHODS = ['original', 'clahe', 'gabor', 'bilat_clahe']
NAME = {'original': 'E1 Original', 'clahe': 'E2 CLAHE', 'gabor': 'E3 Gabor', 'bilat_clahe': 'Bilateral+CLAHE',
        'E4': 'E4 Quality-guided (4 methods)', 'E4_3': 'E4 Quality-guided (3 methods)'}
LEVELS = ['Low', 'Medium', 'High']
QCOLS = ['contrast', 'variance', 'ridge']
PROTO_LABEL = {'std': 'Standard (altered images as given)', 'hard': 'Hard (altered + synthetic degradation)'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save_npz(path, **kw):
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def save_csv(df, path, index=False):
    tmp = path + '.tmp'
    df.to_csv(tmp, index=index)
    os.replace(tmp, path)


# ------------------------------------------------------------------ arguments
def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=os.path.join(HERE, '..'), help='folder that contains Real/ and Altered/')
    ap.add_argument('--out', default=os.path.join(HERE, 'out'), help='output + checkpoint folder')
    ap.add_argument('--n', type=int, default=200, help='number of subjects (first N ids)')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--val-hard', type=int, default=1800)
    ap.add_argument('--test-hard', type=int, default=2400)
    ap.add_argument('--val-std', type=int, default=600)
    ap.add_argument('--test-std', type=int, default=600)
    ap.add_argument('--no-seg', action='store_true', help='ablation: no segmentation (whole image is the ROI)')
    ap.add_argument('--deg-scale', type=float, default=1.0, help='scale of the synthetic degradation severity (1.0 = Hard protocol; e.g. 0.5 = lighter, extra protocol)')
    ap.add_argument('--budget', type=float, default=0, help='stop gracefully after this many seconds (0 = no limit)')
    ap.add_argument('--steps', default='split,extract,match,analyze')
    ap.add_argument('--compare', default=None, help='another --out folder (e.g. the no-seg run) to compare with')
    return ap.parse_args()


def find_root(data):
    for c in [data, os.path.join(data, 'SOCOFing')]:
        if os.path.isdir(os.path.join(c, 'Real')) and os.path.isdir(os.path.join(c, 'Altered')):
            return os.path.abspath(c)
    sys.exit(f'ERROR: could not find Real/ and Altered/ inside {data}')


# ------------------------------------------------------------------ step 1: split
def step_split(a, root, out):
    import lib
    cfg = dict(n=a.n, seg=not a.no_seg, val_hard=a.val_hard, test_hard=a.test_hard, val_std=a.val_std, test_std=a.test_std)
    if a.deg_scale != 1.0:
        cfg['deg_scale'] = a.deg_scale        # only written for the extra lighter protocol, so older run folders stay valid
    cp = f'{out}/config.json'
    if os.path.exists(cp):
        old = json.load(open(cp))
        if old != cfg:
            sys.exit(f'ERROR: {out} was created with different settings:\n  old {old}\n  new {cfg}\nUse a new --out folder.')
    else:
        json.dump(cfg, open(cp, 'w'), indent=1)
    mp_ = f'{out}/meta.csv'
    if os.path.exists(mp_):
        return
    rows = []
    for fn in sorted(os.listdir(f'{root}/Real')):
        if fn.lower().endswith('.bmp'):
            d = lib.parse(fn)
            if d['sid'] <= a.n:
                rows.append(dict(rel=f'Real/{fn}', kind='ref', level='', **d))
    for lvl in ['Easy', 'Medium', 'Hard']:
        for fn in sorted(os.listdir(f'{root}/Altered/Altered-{lvl}')):
            if fn.lower().endswith('.bmp'):
                d = lib.parse(fn)
                if d['sid'] <= a.n:
                    rows.append(dict(rel=f'Altered/Altered-{lvl}/{fn}', kind='query', level=lvl, **d))
    df = pd.DataFrame(rows)
    subs = np.random.RandomState(42).permutation(np.arange(1, a.n + 1))     # split BY SUBJECT -> no leakage
    val = set(subs[:int(round(0.3 * a.n))].tolist())
    df['split'] = np.where(df.sid.isin(val), 'val', 'test')
    assert not (set(df[df.split == 'val'].sid) & set(df[df.split == 'test'].sid))
    df['rank'] = -1                                                          # fixed random order of queries inside each split
    for sp in ['val', 'test']:
        idx = df.index[(df.kind == 'query') & (df.split == sp)].to_numpy()
        perm = np.random.RandomState(0).permutation(idx)
        df.loc[perm, 'rank'] = np.arange(len(perm))
    save_csv(df, mp_)
    log('SPLIT done: subjects val/test =', len(val), a.n - len(val))
    print(df.groupby(['kind', 'split']).size().to_string())


def build_jobs(a, out):
    df = pd.read_csv(f'{out}/meta.csv', keep_default_na=False)
    df['level'] = df['level'].astype(str)
    refs = df[df.kind == 'ref']
    parts = [pd.DataFrame(dict(id=refs.index, row=refs.index, proto='ref', hard=0))]
    for proto, hard, nv, nt in [('std', 0, a.val_std, a.test_std), ('hard', 1, a.val_hard, a.test_hard)]:
        for sp, n in (('val', nv), ('test', nt)):
            s = df[(df.kind == 'query') & (df.split == sp) & (df['rank'] < n)].sort_values('rank')
            parts.append(pd.DataFrame(dict(id=s.index + (OFF if hard else 0), row=s.index, proto=proto, hard=hard)))
    J = pd.concat(parts, ignore_index=True)
    J = J.join(df[['kind', 'split', 'rank', 'base', 'level', 'rel']], on='row')
    return df, J


# ------------------------------------------------------------------ step 2: extract
def step_extract(a, root, out, J, deadline):
    import lib
    ctx = mp.get_context('spawn')
    ok = True
    for method in METHODS:
        d = f'{out}/feat/{method}'
        os.makedirs(d, exist_ok=True)
        if os.path.exists(f'{d}/rows.npy'):
            continue
        starts = list(range(0, len(J), SHARD))
        todo = [s for s in starts if not os.path.exists(f'{d}/s{s:06d}.npz')]
        if todo:
            t0 = time.time()
            with ctx.Pool(a.workers) as pool:
                for k, s in enumerate(todo):
                    if time.time() > deadline:
                        ok = False
                        break
                    sub = J.iloc[s:s + SHARD]
                    args = [(int(r.id), os.path.join(root, r.rel), method, bool(r.hard)) for r in sub.itertuples()]
                    res = pool.map(lib.extract_worker, args, chunksize=10)
                    qual = np.array([[r[3].get(c, np.nan) for c in QCOLS + ['fg']] for r in res], np.float64)
                    save_npz(f'{d}/s{s:06d}.npz', ids=np.array([r[0] for r in res], np.int64),
                             counts=np.array([len(r[1]) for r in res], np.int64),
                             pts=np.concatenate([r[1] for r in res]).astype(np.float32),
                             des=np.concatenate([r[2] for r in res]).astype(np.uint8),
                             ms=np.array([r[4] for r in res], np.float64), qual=qual)
                    el = time.time() - t0
                    log(f'extract {method}: shard {starts.index(s) + 1}/{len(starts)}  ({el / (k + 1):.1f}s per shard)')
        if not ok:
            return False
        parts = [np.load(f'{d}/s{s:06d}.npz') for s in starts]
        counts = np.concatenate([p['counts'] for p in parts])
        ids = np.concatenate([p['ids'] for p in parts])
        np.save(f'{d}/rows.npy', ids)             # rows.npy is written LAST -> marks the method as merged
        np.save(f'{d}/offsets.npy', np.concatenate([[0], np.cumsum(counts)]))
        np.save(f'{d}/pts.npy', np.concatenate([p['pts'] for p in parts]))
        np.save(f'{d}/des.npy', np.concatenate([p['des'] for p in parts]))
        np.save(f'{d}/ms.npy', np.concatenate([p['ms'] for p in parts]))
        if method == 'original':
            q = pd.DataFrame(np.concatenate([p['qual'] for p in parts]), columns=QCOLS + ['fg'])
            q.insert(0, 'id', ids)
            save_csv(q, f'{d}/quality.csv')
        log(f'extract {method}: MERGED ({len(ids)} images, mean keypoints {counts.mean():.1f})')
    return ok


# ------------------------------------------------------------------ step 3: match
def step_match(a, out, J, deadline):
    import lib
    ctx = mp.get_context('spawn')
    bases = {int(i): b for i, b in zip(J.id, J.base)}
    os.makedirs(f'{out}/res', exist_ok=True)
    ok = True
    for proto, sp in [('std', 'val'), ('std', 'test'), ('hard', 'val'), ('hard', 'test')]:
        q = J[(J.proto == proto) & (J.split == sp)].sort_values('rank')
        qids = [int(i) for i in q.id]
        gal = [int(i) for i in J[(J.proto == 'ref') & (J.split == sp)].id]
        chunks = [qids[k:k + CH] for k in range(0, len(qids), CH)]
        for method in METHODS:
            tag = f'{method}_{proto}_{sp}'
            d = f'{out}/res/{tag}'
            if os.path.exists(f'{out}/res/{tag}.csv'):
                continue
            os.makedirs(d, exist_ok=True)
            todo = [k for k in range(len(chunks)) if not os.path.exists(f'{d}/c{k:04d}.csv')]
            if todo:
                if not os.path.exists(f'{out}/feat/{method}/rows.npy'):
                    log('match: features of', method, 'are not ready'); return False
                t0 = time.time()
                with ctx.Pool(a.workers, initializer=lib.match_init, initargs=(f'{out}/feat/{method}', gal, bases)) as pool:
                    for n, k in enumerate(todo):
                        if time.time() > deadline:
                            ok = False
                            break
                        res = pool.map(lib.match_run, chunks[k], chunksize=5)
                        save_csv(pd.DataFrame(res), f'{d}/c{k:04d}.csv')
                        el = time.time() - t0
                        log(f'match {tag}: chunk {len(chunks) - len(todo) + n + 1}/{len(chunks)}  ETA {(len(todo) - n - 1) * el / (n + 1) / 60:.1f} min')
            if not ok:
                return False
            allr = pd.concat([pd.read_csv(f'{d}/c{k:04d}.csv') for k in range(len(chunks))])
            save_csv(allr, f'{out}/res/{tag}.csv')
            log(f'match {tag}: DONE  queries={len(allr)}  Rank-1={allr.correct.mean() * 100:.1f}%  {allr.t.mean():.2f}s/query')
    return ok


# ------------------------------------------------------------------ step 4: analyze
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


def analyse_proto(out, J, proto):
    files = {(m, sp): f'{out}/res/{m}_{proto}_{sp}.csv' for m in METHODS for sp in ['val', 'test']}
    if not all(os.path.exists(f) for f in files.values()):
        return None
    q = pd.read_csv(f'{out}/feat/original/quality.csv').set_index('id')
    vid = J[(J.proto == proto) & (J.split == 'val')].id.values
    vq = q.loc[vid]
    refd = {c: np.sort(vq[c].values) for c in QCOLS}
    comp = lambda x: np.mean([np.searchsorted(refd[c], x[c].values) / len(vq) for c in QCOLS], axis=0)  # percentile vs VALIDATION
    t1, t2 = np.percentile(comp(vq), [100 / 3, 200 / 3])
    lab = lambda x: pd.Series(np.where(comp(x) < t1, 'Low', np.where(comp(x) < t2, 'Medium', 'High')), index=x.index)

    def table(sp):
        R = {m: pd.read_csv(files[(m, sp)]).set_index('qi') for m in METHODS}
        idx = sorted(set.intersection(*[set(r.index) for r in R.values()]))
        T = pd.DataFrame({m: R[m].loc[idx].correct.astype(int) for m in METHODS})
        T['quality'] = lab(q.loc[idx])
        return T, R

    V, _ = table('val')
    acc = V.groupby('quality')[METHODS].mean()
    rule = {}
    for l in LEVELS:                      # learned on VALIDATION only; ties -> original (cheapest)
        rule[l] = max(METHODS, key=lambda m: (round(acc.loc[l, m], 6), m == 'original')) if l in acc.index else 'original'
    T, R = table('test')
    T['level'] = J.set_index('id').level.loc[T.index]
    T['E4_method'] = [rule[x] for x in T.quality]
    T['E4'] = [T.loc[i, rule[T.loc[i, 'quality']]] for i in T.index]
    base3 = METHODS[:3]                      # the original three methods: rule learned on validation among these only (kept for comparison)
    rule3 = {l: (max(base3, key=lambda m: (round(acc.loc[l, m], 6), m == 'original')) if l in acc.index else 'original') for l in LEVELS}
    T['E4_3'] = [T.loc[i, rule3[T.loc[i, 'quality']]] for i in T.index]
    # timings / keypoints on the test queries
    rows = np.load(f'{out}/feat/original/rows.npy')
    tm = {}
    for m in METHODS:
        r = np.load(f'{out}/feat/{m}/rows.npy'); ms = np.load(f'{out}/feat/{m}/ms.npy'); off = np.load(f'{out}/feat/{m}/offsets.npy')
        pos = pd.Series(np.arange(len(r)), index=r).loc[T.index].values
        tm[m] = dict(enh_ms=float(ms[pos].mean()), kp=float((off[pos + 1] - off[pos]).mean()),
                     match_s=float(R[m].loc[T.index].t.mean()), inliers=float(R[m].loc[T.index].score.mean()))
    return dict(T=T, V=V, rule=rule, rule3=rule3, thr=(float(t1), float(t2)), acc=acc, tm=tm, nval=len(V))


def step_analyze(a, out, J):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ad = f'{out}/analysis'; os.makedirs(ad, exist_ok=True)
    cfg = json.load(open(f'{out}/config.json'))
    if cfg.get('deg_scale'):
        PROTO_LABEL['hard'] = f"Lighter degradation, extra protocol (altered + synthetic degradation, severity x{cfg['deg_scale']})"
    ntest = int(cfg['n'] - round(0.3 * cfg['n'])); nval = int(round(0.3 * cfg['n']))
    A = {p: analyse_proto(out, J, p) for p in ['std', 'hard']}
    if any(v is None for v in A.values()):
        log('analyze: matching is not finished yet -> nothing to analyse'); return False
    L = [f"# Results  (subjects: {nval} validation / {ntest} test; segmentation = {'ON' if cfg['seg'] else 'OFF'})"]
    J_ = {}
    for p, o in A.items():
        T = o['T']; n = len(T)
        L += [f'\n### {PROTO_LABEL[p]} - test queries: {n} (fixed random sample of the {ntest} test subjects; validation queries: {o["nval"]})\n',
              f"Quality thresholds (composite percentile score, fitted on validation): Low < {o['thr'][0]:.3f} <= Medium < {o['thr'][1]:.3f} <= High",
              'Rule learned on validation (4 methods): ' + ', '.join(f'{k} -> {v}' for k, v in o['rule'].items()) + '; among the first 3 methods only: ' + ', '.join(f'{k} -> {v}' for k, v in o['rule3'].items()) + '\n',
              '| Experiment | Rank-1 (%) | 95% CI | Low | Medium | High |', '|---|---|---|---|---|---|']
        J_[p] = {}
        for m in METHODS + ['E4', 'E4_3']:
            k = int(T[m].sum()); lo, hi = wilson(k, n)
            by = (T.groupby('quality')[m].mean() * 100).reindex(LEVELS)
            L.append(f'| {NAME[m]} | {100 * k / n:.1f} | {100 * lo:.1f}-{100 * hi:.1f} | {by["Low"]:.1f} | {by["Medium"]:.1f} | {by["High"]:.1f} |')
            J_[p][m] = dict(rank1=100 * k / n, ci=[100 * lo, 100 * hi], by_quality={l: float(by[l]) for l in LEVELS})
        L.append('\nQueries per quality level (test): ' + ', '.join(f'{k}={v}' for k, v in T.quality.value_counts().reindex(LEVELS).fillna(0).astype(int).items()))
        for m in METHODS:
            b = int(((T.E4 == 1) & (T[m] == 0)).sum()); c = int(((T.E4 == 0) & (T[m] == 1)).sum())
            L.append(f'- E4 vs {NAME[m]}: E4 right/{m} wrong = {b}, E4 wrong/{m} right = {c}, exact McNemar p = {mcnemar(b, c):.4f}')
            J_[p][f'mcnemar_E4_vs_{m}'] = dict(b=b, c=c, p=mcnemar(b, c))
        cols_ = METHODS + ['E4']
        L += ['\nBy alteration level (Rank-1 %):', '| Level | n | ' + ' | '.join(NAME[m].split(' ')[0] if m.startswith('E') else NAME[m] for m in cols_) + ' |', '|---|---|' + '---|' * len(cols_)]
        for l in ['Easy', 'Medium', 'Hard']:
            s = T[T.level == l]
            if len(s):
                L.append(f'| {l} | {len(s)} | ' + ' | '.join(f'{100 * s[m].mean():.1f}' for m in cols_) + ' |')
        L.append('\nMethod used by E4 on test: ' + ', '.join(f'{k}={v}' for k, v in T.E4_method.value_counts().items()))
        L += ['\nComputational cost (per query / per image; indicative, depends on the machine):', '| Method | Enhancement (ms/image) | Keypoints/image | Matching (s/query) | Mean top RANSAC inliers |', '|---|---|---|---|---|']
        for m in METHODS:
            t = o['tm'][m]; L.append(f"| {NAME[m]} | {t['enh_ms']:.1f} | {t['kp']:.0f} | {t['match_s']:.2f} | {t['inliers']:.1f} |")
        J_[p]['timing'] = o['tm']; J_[p]['rule'] = o['rule']; J_[p]['n_test'] = n
        T.to_csv(f'{ad}/T_{p}.csv', index_label='id')
    L.append('\n### Robustness (Rank-1 drop, Standard -> Hard; different query samples of the same test subjects)\n')
    for m in METHODS:
        x = A['std']['T'][m].mean() * 100; y = A['hard']['T'][m].mean() * 100
        L.append(f'- {NAME[m]}: {x:.1f}% -> {y:.1f}%  (drop {x - y:.1f} points)')
    open(f'{ad}/results.md', 'w', encoding='utf-8').write('\n'.join(L))
    json.dump(J_, open(f'{ad}/results.json', 'w'), indent=1)
    print('\n'.join(L))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axx, p in zip(ax, ['std', 'hard']):
        T = A[p]['T']; cats = LEVELS + ['All']; ms_ = METHODS + ['E4']; w = 0.8 / len(ms_)
        for j, m in enumerate(ms_):
            v = [T[T.quality == c][m].mean() * 100 for c in LEVELS] + [T[m].mean() * 100]
            axx.bar(np.arange(4) + (j - (len(ms_) - 1) / 2) * w, v, w, label=NAME[m])
        axx.set_xticks(range(4)); axx.set_xticklabels(cats); axx.set_title(p.replace('std', 'Standard').replace('hard', 'Hard') + ' protocol', fontsize=10)
        axx.set_xlabel('Fingerprint quality level'); axx.grid(axis='y', alpha=.3)
    ax[0].set_ylabel('Rank-1 accuracy (%)')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig(f'{ad}/fig_results.png', dpi=160); plt.close()

    steps = ['Fingerprint image', 'Preprocessing\n(grayscale, denoise)',
             'Segmentation\n(Otsu on texture map + morphology -> ROI)' if cfg['seg'] else 'No segmentation (ablation)',
             'Normalisation inside ROI + resize',
             'Quality assessment on the segmented, un-enhanced image\n(contrast, variance, ridge visibility -> Low/Medium/High)',
             'Enhancement candidates\nOriginal / CLAHE / Gabor / Bilateral+CLAHE', 'Quality-guided selection\n(rule learned on validation only)',
             'Fingerprint matching\n(SIFT + ratio test + RANSAC)', 'Predicted identity -> Rank-1 accuracy']
    fig, axx = plt.subplots(figsize=(6, 10)); axx.axis('off'); axx.set_xlim(0, 1); axx.set_ylim(0, len(steps))
    for i, s in enumerate(steps):
        y = len(steps) - 1 - i
        axx.text(0.5, y + 0.5, s, ha='center', va='center', fontsize=9, bbox=dict(boxstyle='round,pad=0.5', fc='#eaf1fb', ec='#3b6ea8'))
        if i < len(steps) - 1:
            axx.annotate('', xy=(0.5, y + 0.02), xytext=(0.5, y + 0.2), arrowprops=dict(arrowstyle='->', color='#3b6ea8'))
    plt.tight_layout(); plt.savefig(f'{ad}/fig_pipeline.png', dpi=160); plt.close()
    log('analyze: wrote', ad)
    return True


def step_compare(out, other):
    ca = json.load(open(f'{out}/config.json')); cb = json.load(open(f'{other}/config.json'))
    la = 'with segmentation' if ca['seg'] else 'without segmentation'
    lb = 'with segmentation' if cb['seg'] else 'without segmentation'
    L = [f'# Effect of segmentation: {la} (this run) vs {lb} (other run)']
    for p in ['std', 'hard']:
        fa, fb = f'{out}/analysis/T_{p}.csv', f'{other}/analysis/T_{p}.csv'
        if not (os.path.exists(fa) and os.path.exists(fb)):
            L.append(f'\n({p}: analysis missing in one of the runs)'); continue
        A = pd.read_csv(fa).set_index('id'); B = pd.read_csv(fb).set_index('id')
        idx = A.index.intersection(B.index)
        L += [f'\n### {PROTO_LABEL[p]} - {len(idx)} common test queries\n', f'| Experiment | {la} (%) | {lb} (%) | Difference (points) | McNemar p |', '|---|---|---|---|---|']
        for m in METHODS + ['E4', 'E4_3']:
            x, y = A.loc[idx, m], B.loc[idx, m]
            b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum())
            L.append(f'| {NAME[m]} | {100 * x.mean():.1f} | {100 * y.mean():.1f} | {100 * (x.mean() - y.mean()):+.1f} | {mcnemar(b, c):.4f} |')
    open(f'{out}/analysis/results_compare.md', 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))


# ------------------------------------------------------------------ main
def main():
    a = get_args()
    root = find_root(a.data)
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    os.environ['FP_DATA'] = root; os.environ['FP_OUT'] = out; os.environ['FP_SEG'] = '0' if a.no_seg else '1'; os.environ['FP_DEGSCALE'] = str(a.deg_scale)   # read by lib.py (also in spawned workers)
    steps = [s.strip() for s in a.steps.split(',')]
    deadline = time.time() + a.budget if a.budget > 0 else float('inf')
    log(f'data={root}\n         out={out}\n         N={a.n}  segmentation={"OFF" if a.no_seg else "ON"}  workers={a.workers}')
    step_split(a, root, out)
    df, J = build_jobs(a, out)
    log(f'jobs: {len(J)} images to process ({(J.proto == "ref").sum()} references, {(J.proto == "std").sum()} standard queries, {(J.proto == "hard").sum()} hard queries)')
    done = True
    if 'extract' in steps:
        done = step_extract(a, root, out, J, deadline) and done
    if 'match' in steps and done:
        done = step_match(a, out, J, deadline) and done
    if 'analyze' in steps and done:
        step_analyze(a, out, J)
        if a.compare:
            step_compare(out, os.path.abspath(a.compare))
    elif 'compare' in steps or (a.compare and 'analyze' not in steps):
        step_compare(out, os.path.abspath(a.compare))
    if not done:
        log('NOT FINISHED (time budget reached or data missing) -> run the SAME command again to continue; finished parts are kept.')
    else:
        log('ALL REQUESTED STEPS FINISHED')


if __name__ == '__main__':
    main()
