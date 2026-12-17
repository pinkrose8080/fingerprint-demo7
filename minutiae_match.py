"""Stage 2: SIFT shortlist (top-K) + minutiae matching (Hough alignment) + fusion.  Works on the SAME run folder as run_all.py
(needs <out>/meta.csv, config.json and feat/<method>/ from the extract step).

  run     : for every query: SIFT top-K candidates (same SIFT/RANSAC as run_all) + a minutiae score for each candidate.
            saves <out>/minu_res/<method>_<proto>_<split>.csv   (also gives CMC Rank-1/5/10 later)
  analyze : prints, per method, Rank-1 for SIFT alone, minutiae alone (re-ranking the K), and SIFT+w*minutiae fusion.

Usage (Colab), validation first, only AFTER the main run is finished (2 cores only):
  !python {CODE}/minutiae_match.py run --data {DATA} --code {CODE} --out {OUT_SEG} --proto hard --split val --limit 20   # timing test
  !python {CODE}/minutiae_match.py run --data {DATA} --code {CODE} --out {OUT_SEG} --proto hard --split val --budget 9000
  !python {CODE}/minutiae_match.py analyze --out {OUT_SEG} --proto hard --split val
  (test, once, after the decision:)  ... run --split test ...  then  analyze --split test --mode fusen --w 1.0   (the mode/w chosen on validation)
Rule fixed in advance: fusion is adopted only if it beats SIFT alone by >= 2.0 points on Bilateral+CLAHE on VALIDATION;
the weight w comes from the fixed grid below, chosen on validation only; the test is then run ONCE with that w."""
import argparse, os, sys, json, time, pickle, types
import numpy as np, pandas as pd

METHODS = ['original', 'clahe', 'gabor', 'bilat_clahe']
WGRID = [0.25, 0.5, 1.0, 2.0, 4.0]          # fixed grid for the fusion weight (validation only)
CH = 100


# ---------------------------------------------------------------- minutiae extraction
def skeleton_of(e, p, roi2):
    import cv2
    from skimage.morphology import skeletonize, remove_small_objects
    ee = e.astype(np.float32)
    if roi2.sum() > 50 and np.corrcoef(ee[roi2], p.astype(np.float32)[roi2])[0, 1] < 0:
        ee = 255 - ee
    b = cv2.adaptiveThreshold(ee.astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3) > 0
    inner = cv2.erode(roi2.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    try:
        cleaned = remove_small_objects(b & inner, max_size=20)          # newer scikit-image
    except TypeError:
        cleaned = remove_small_objects(b & inner, min_size=21)          # older scikit-image (same effect)
    return skeletonize(cleaned)


def minutiae_of(sk, roi2, border=14, min_dist=8):
    """Crossing Number (1 = ending, 3 = bifurcation) + border filter + close-pair filter."""
    import cv2
    s = sk.astype(np.uint8); pad = np.pad(s, 1)
    nb = [pad[0:-2, 1:-1], pad[0:-2, 2:], pad[1:-1, 2:], pad[2:, 2:], pad[2:, 1:-1], pad[2:, 0:-2], pad[1:-1, 0:-2], pad[0:-2, 0:-2]]
    cn = sum(np.abs(nb[i].astype(int) - nb[(i + 1) % 8].astype(int)) for i in range(8)) // 2
    ys, xs = np.nonzero((s == 1) & ((cn == 1) | (cn == 3)))
    t = cn[ys, xs]
    keep = cv2.erode(roi2.astype(np.uint8), np.ones((2 * border + 1, 2 * border + 1), np.uint8)) > 0
    m = keep[ys, xs]; ys, xs, t = ys[m], xs[m], t[m]
    pts = np.stack([xs, ys], 1).astype(np.float32)
    ok = np.ones(len(pts), bool)
    for i in range(len(pts)):
        if not ok[i]: continue
        d = np.hypot(*(pts - pts[i]).T); d[i] = 1e9
        close = (d < min_dist) & ok
        if close.any(): ok[i] = False; ok[close] = False
    return pts[ok], t[ok]


def extract_one(args):
    """-> (id, array N x 4: x, y, ridge orientation in [0,pi), type 1/3).  Same preprocessing as run_all (degradation seeded by id)."""
    i, path, method, hard = args[:4]
    border, min_dist = (args[4], args[5]) if len(args) > 4 else (14, 8)
    import lib
    g, roi, p, roi2 = lib.preprocess(path, i if hard else None)
    e = lib.ENHANCERS[method](p, roi2)
    pts, typ = minutiae_of(skeleton_of(e, p, roi2), roi2, border=border, min_dist=min_dist)
    th, _ = lib.orientation_field(p, 16)                      # gradient direction; ridge direction = +90 deg
    if len(pts):
        yy = np.clip(pts[:, 1].astype(int), 0, th.shape[0] - 1); xx = np.clip(pts[:, 0].astype(int), 0, th.shape[1] - 1)
        ang = np.mod(th[yy, xx] + np.pi / 2, np.pi)
    else:
        ang = np.zeros(0)
    return int(i), np.column_stack([pts, ang, typ]).astype(np.float32) if len(pts) else np.zeros((0, 4), np.float32), p.shape


# ---------------------------------------------------------------- minutiae matching (Hough alignment)
def adiff(a, b):                                               # difference of two orientations mod pi, in [0, pi/2]
    d = np.mod(a - b, np.pi)
    return np.minimum(d, np.pi - d)


def minutiae_score(Q, G, c, R=12.0, tol=np.deg2rad(25), tbin=14.0, dths=np.deg2rad(np.arange(-24, 25, 6))):
    """Number of minutiae pairs that agree after the best rigid alignment (rotation limited to +-24 deg: SOCOFing is pre-aligned).
    Hough voting on (rotation, translation), then the best 3 hypotheses are refined by counting mutual-nearest pairs."""
    if len(Q) < 4 or len(G) < 4: return 0
    same = Q[:, 3][:, None] == G[:, 3][None, :]
    dA = np.mod(G[:, 2][None, :] - Q[:, 2][:, None], np.pi)    # orientation change needed, mod pi
    qc = Q[:, :2] - c
    cands = []
    for dth in dths:
        ok = same & (adiff(dA, np.mod(dth, np.pi)) < np.deg2rad(15))
        if not ok.any(): continue
        co, si = np.cos(dth), np.sin(dth)
        qr = np.stack([qc[:, 0] * co - qc[:, 1] * si, qc[:, 0] * si + qc[:, 1] * co], 1) + c
        ii, jj = np.nonzero(ok)
        t = G[jj, :2] - qr[ii]
        kx = np.floor(t[:, 0] / tbin).astype(int) + 200; ky = np.floor(t[:, 1] / tbin).astype(int) + 200
        key = kx * 401 + ky
        if key.min() < 0: continue
        h = np.bincount(key)
        b = int(h.argmax()); sel = key == b
        cands.append((int(h[b]), dth, t[sel].mean(0)))
    if not cands: return 0
    cands.sort(key=lambda x: -x[0])
    best = 0
    for votes, dth, t in cands[:3]:
        co, si = np.cos(dth), np.sin(dth)
        qr = np.stack([qc[:, 0] * co - qc[:, 1] * si, qc[:, 0] * si + qc[:, 1] * co], 1) + c + t
        D = np.hypot(qr[:, 0][:, None] - G[:, 0][None, :], qr[:, 1][:, None] - G[:, 1][None, :])
        valid = same & (D < R) & (adiff(dA, np.mod(dth, np.pi)) < tol)
        D = np.where(valid, D, np.inf)
        j_of_i = D.argmin(1); i_of_j = D.argmin(0)
        has = np.isfinite(D[np.arange(len(Q)), j_of_i])
        mutual = has & (i_of_j[j_of_i] == np.arange(len(Q)))
        best = max(best, int(mutual.sum()))
    return best


# ---------------------------------------------------------------- worker: SIFT top-K + minutiae score
_W = {}
def w_init(featdir, gal, bases, minu, center, topk):
    import lib
    lib.match_init(featdir, gal, bases)
    _W.update(gal=gal, bases=bases, minu=minu, center=np.array(center, np.float32), topk=topk)


def w_match(qi):
    import cv2, lib
    ratio, _, rth = lib._M['cfg']; G = lib._M['G']; bf = lib._M['bf']; gal = _W['gal']; K = _W['topk']; t0 = time.perf_counter()
    qp, qd = lib.feat_of(qi)
    cnt = np.zeros(len(G), int); goods = [None] * len(G)
    if len(qd) >= 2:
        for j, (gp, gd) in enumerate(G):
            if len(gd) < 2: continue
            m = bf.knnMatch(qd, gd, k=2)
            good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
            cnt[j] = len(good); goods[j] = good
    top = np.argsort(-cnt)[:K]
    score = np.zeros(len(G), int)
    for j in top:
        if cnt[j] >= 3:
            src = np.float32([qp[m.queryIdx] for m in goods[j]]); dst = np.float32([G[j][0][m.trainIdx] for m in goods[j]])
            _, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=rth)
            score[j] = int(inl.sum()) if inl is not None else 0
    order = top[np.lexsort((-cnt[top], -score[top]))]          # SIFT ranking inside the shortlist (same rule as run_all's top-1)
    Q = _W['minu'][qi]
    ms = [minutiae_score(Q, _W['minu'][gal[j]], _W['center']) for j in order]
    cb = [_W['bases'][gal[j]] for j in order]
    ng = [len(_W['minu'][gal[j]]) for j in order]
    return dict(qi=qi, qbase=_W['bases'][qi], nq=len(Q), ng=';'.join(str(x) for x in ng), cand=';'.join(cb), sift=';'.join(str(int(score[j])) for j in order),
                cnt=';'.join(str(int(cnt[j])) for j in order), minu=';'.join(str(int(x)) for x in ms), t=time.perf_counter() - t0)


# ---------------------------------------------------------------- driver
def load_job(a):
    sys.path.insert(0, a.code); os.environ['FP_DATA'] = a.data
    cfg = json.load(open(f'{a.out}/config.json'))
    os.environ['FP_SEG'] = '1' if cfg.get('seg', True) else '0'
    if 'deg_scale' in cfg: os.environ['FP_DEGSCALE'] = str(cfg['deg_scale'])
    import run_all
    ns = types.SimpleNamespace(val_std=cfg['val_std'], test_std=cfg['test_std'], val_hard=cfg['val_hard'], test_hard=cfg['test_hard'])
    df, J = run_all.build_jobs(ns, a.out)
    return run_all.find_root(a.data), J


def cmd_run(a):
    import multiprocessing as mp
    root, J = load_job(a); ctx = mp.get_context('spawn'); hard = a.proto == 'hard'
    q = J[(J.proto == a.proto) & (J.split == a.split)].sort_values('rank')
    if a.limit: q = q.head(a.limit)
    gal_df = J[(J.proto == 'ref') & (J.split == a.split)]
    gal = [int(i) for i in gal_df.id]; bases = {int(i): b for i, b in zip(J.id, J.base)}
    qids = [int(i) for i in q.id]; deadline = time.time() + (a.budget if a.budget else 1e12)
    os.makedirs(f'{a.out}/minu_res', exist_ok=True); os.makedirs(f'{a.out}/minu', exist_ok=True)
    for method in a.methods:
        sfx = '' if (a.border, a.min_dist) == (14, 8) else f'_b{a.border}_d{int(a.min_dist)}'
        tag = f'{method}_{a.proto}_{a.split}{sfx}' + (f'_lim{a.limit}' if a.limit else '')
        final = f'{a.out}/minu_res/{tag}.csv'
        if os.path.exists(final): continue
        pk = f'{a.out}/minu/{method}_{a.proto}_{a.split}{sfx}.pkl'
        need = set(gal) | set(qids)
        minu, shape = (pickle.load(open(pk, 'rb')) if os.path.exists(pk) else ({}, None))
        todo = [i for i in need if i not in minu]
        if todo:
            t0 = time.time(); rel = dict(zip(J.id, J.rel))
            jobs = [(i, f'{root}/{rel[i]}', method, (i >= 10_000_000), a.border, a.min_dist) for i in todo]
            with ctx.Pool(a.workers) as pool:
                for n, (i, arr, shp) in enumerate(pool.imap_unordered(extract_one, jobs, chunksize=10)):
                    minu[i] = arr; shape = shp
                    if n % 200 == 199: print(f'{method}: minutiae {n + 1}/{len(jobs)}  ({(time.time() - t0) / 60:.1f} min)', flush=True)
            pickle.dump((minu, shape), open(pk, 'wb'))
            print(f'{method}: minutiae extracted for {len(todo)} images, mean {np.mean([len(minu[i]) for i in todo]):.1f} per image', flush=True)
        d = f'{a.out}/minu_res/{tag}'; os.makedirs(d, exist_ok=True)
        chunks = [qids[k:k + CH] for k in range(0, len(qids), CH)]
        pending = [k for k in range(len(chunks)) if not os.path.exists(f'{d}/c{k:04d}.csv')]
        center = (shape[1] / 2, shape[0] / 2)
        t0 = time.time(); stop = False
        with ctx.Pool(a.workers, initializer=w_init, initargs=(f'{a.out}/feat/{method}', gal, bases, minu, center, a.topk)) as pool:
            for n, k in enumerate(pending):
                if time.time() > deadline: stop = True; break
                res = pool.map(w_match, chunks[k], chunksize=5)
                pd.DataFrame(res).to_csv(f'{d}/c{k:04d}.csv', index=False)
                el = time.time() - t0
                print(f'{tag}: chunk {len(chunks) - len(pending) + n + 1}/{len(chunks)}  ETA {(len(pending) - n - 1) * el / (n + 1) / 60:.1f} min  ({el / ((n + 1) * len(chunks[k])):.2f} s/query)', flush=True)
        if stop:
            print('BUDGET REACHED: run the same command again to resume.'); return
        allr = pd.concat([pd.read_csv(f'{d}/c{k:04d}.csv') for k in range(len(chunks))]); allr.to_csv(final, index=False)
        print(f'{tag}: DONE {len(allr)} queries', flush=True)
    print('ALL DONE')


def parse_rows(df):
    out = []
    for r in df.itertuples():
        m = np.array([int(x) for x in str(r.minu).split(';')], float)
        ng = np.array([int(x) for x in str(r.ng).split(';')], float)
        mn = 100.0 * m / np.sqrt(np.maximum(r.nq, 1) * np.maximum(ng, 1))          # normalised minutiae score (percent)
        out.append((r.qbase, r.cand.split(';'), np.array([int(x) for x in str(r.sift).split(';')]), m, mn))
    return out


def acc_of(rows, w, mode):
    """modes: sift | minu (raw count) | minun (normalised) | fuse (sift + w*raw) | fusen (sift + w*normalised)"""
    ok = []
    for qb, cand, s, m, mn in rows:
        v = {'sift': s, 'minu': m, 'minun': mn, 'fuse': s + w * m, 'fusen': s + w * mn}[mode].astype(float)
        j = int(np.lexsort((-s, -v))[0]); ok.append(cand[j] == qb)
    return 100 * np.mean(ok)


def cmc_of(rows, k):                                              # rank by SIFT order inside the shortlist
    return 100 * np.mean([qb in cand[:k] for qb, cand, s, m, mn in rows])


def cmd_analyze(a):
    sfx = '' if (a.border, a.min_dist) == (14, 8) else f'_b{a.border}_d{int(a.min_dist)}'
    CONF = [('fuse', w) for w in WGRID] + [('fusen', w) for w in WGRID]          # 10 fixed configurations, chosen on validation only
    L = [f'# SIFT vs minutiae vs fusion  ({a.proto}, {a.split}, shortlist K={a.topk})', '',
         '| Method | n | SIFT Rank-1 | Rank-5 | Rank-10 (= shortlist recall) | Minutiae raw | Minutiae normalised | Best fusion (raw count) | Best fusion (normalised) |',
         '|---|---|---|---|---|---|---|---|---|']
    data = {}
    for m in METHODS:
        f = f'{a.out}/minu_res/{m}_{a.proto}_{a.split}{sfx}.csv'
        if not os.path.exists(f): continue
        rows = parse_rows(pd.read_csv(f)); data[m] = rows
        fr = [(acc_of(rows, w, 'fuse'), w) for w in WGRID]; fn = [(acc_of(rows, w, 'fusen'), w) for w in WGRID]
        br, bn = max(fr), max(fn)
        L.append(f'| {m} | {len(rows)} | {acc_of(rows, 0, "sift"):.1f} | {cmc_of(rows, 5):.1f} | {cmc_of(rows, 10):.1f} | {acc_of(rows, 0, "minu"):.1f} | {acc_of(rows, 0, "minun"):.1f} | {br[0]:.1f} (w={br[1]}) | {bn[0]:.1f} (w={bn[1]}) |')
    L += ['', 'Rank-5/10 are computed inside the SIFT shortlist (K candidates): Rank-10 = share of queries whose true finger is in the shortlist.',
          'Normalised minutiae score = 100 * matched / sqrt(n_query * n_gallery_candidate).',
          'Decision rule (fixed beforehand): choose (raw|normalised, w) = the best of the 10 fixed configurations on bilat_clahe, VALIDATION only;',
          'adopt it only if it beats SIFT alone by >= 2.0 points; use the same configuration for every method; run the test once.']
    if 'bilat_clahe' in data:
        rows = data['bilat_clahe']
        best = max(((acc_of(rows, w, md), md, w) for md, w in CONF), key=lambda x: x[0])
        gain = best[0] - acc_of(rows, 0, 'sift')
        verdict = ('ADOPT' if gain >= 2.0 else 'DO NOT ADOPT') if a.split == 'val' else '(the rule is applied on validation only)'
        L.append(f'\nbilat_clahe: best configuration = {best[1]} with w = {best[2]} ({best[0]:.1f}%), gain over SIFT = {gain:+.1f} points -> {verdict}')
        if a.split != 'val' and a.mode:
            L.append(f'TEST with the validation choice ({a.mode}, w={a.w}): ' + ', '.join(f'{m} {acc_of(r, a.w, a.mode):.1f}' for m, r in data.items()))
    txt = '\n'.join(L); open(f'{a.out}/minu_res/summary_{a.proto}_{a.split}{sfx}.md', 'w').write(txt); print(txt)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['run', 'analyze'])
    ap.add_argument('--data', default=''); ap.add_argument('--code', default='.'); ap.add_argument('--out', required=True)
    ap.add_argument('--proto', default='hard'); ap.add_argument('--split', default='val'); ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--border', type=int, default=14); ap.add_argument('--min_dist', type=float, default=8.0)
    ap.add_argument('--mode', default=''); ap.add_argument('--w', type=float, default=0.0)
    ap.add_argument('--budget', type=float, default=0); ap.add_argument('--methods', nargs='+', default=METHODS)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else cmd_analyze(a)
