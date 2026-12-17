"""Live demo: one damaged fingerprint -> enhancement -> SIFT + RANSAC matching -> answer, for Original and Bilateral + CLAHE.

It uses the same lib.py (pre-processing, segmentation, enhancement) and the same matching rule as the project:
SIFT (at most 300 keypoints), ratio test 0.75, RANSAC with a 3 pixel error limit on the 10 references with the most matches,
and the reference with the most inliers is the answer.
For speed, the demo compares the query with a SMALL gallery (the true finger + N random other fingers), not with all 1,400 references.

Usage (Colab):
  !python {CODE_DIR}/demo.py --data {DATA_ROOT} --code {CODE_DIR}                       # a random damaged query
  !python {CODE_DIR}/demo.py --data {DATA_ROOT} --code {CODE_DIR} --query /path/to/altered_image.BMP
  !python {CODE_DIR}/demo.py --data {DATA_ROOT} --code {CODE_DIR} --seed 7 --n-gallery 200
The figure is saved to /content/demo.png (change it with --save).
"""
import argparse, glob, os, random, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='/content/data'); ap.add_argument('--code', default='/content/code')
ap.add_argument('--query', default='', help='path of an altered image (default: a random one)')
ap.add_argument('--n-gallery', type=int, default=100, help='number of OTHER fingers in the gallery')
ap.add_argument('--deg-scale', default='0.5', help='0.5 = Light damage, 1.0 = Hard damage')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--methods', nargs='+', default=['original', 'bilat_clahe'])
ap.add_argument('--save', default='/content/demo.png')
ap.add_argument('--style', choices=['lines', 'clean', 'paper'], default='lines', help='lines = blue match lines (default), clean = 3 panels per method, paper = publication-style figure (PNG 300 dpi + PDF)')
ap.add_argument('--max-lines', type=int, default=6, help='draw at most this many inlier matches, spread over the fingerprint (0 = draw all)')
ap.add_argument('--show-rejected', action='store_true', help='also draw the matches rejected by RANSAC (red)')
a = ap.parse_args()

root = a.data
for c in [a.data, os.path.join(a.data, 'SOCOFing')]:
    if os.path.isdir(os.path.join(c, 'Real')) and os.path.isdir(os.path.join(c, 'Altered')):
        root = c
os.environ.update(FP_DATA=root, FP_OUT=os.path.dirname(a.save) or '.', FP_SEG='1', FP_DEGSCALE=str(a.deg_scale))
sys.path.insert(0, a.code)
import cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import lib

ALT = re.compile(r'_(Obl|CR|Zcut)$', re.I)


def files(folder):
    out = []
    for ext in ('bmp', 'BMP'):
        out += glob.glob(os.path.join(folder, '**', f'*.{ext}'), recursive=True)
    return sorted(set(out))


def base_of(path):
    return ALT.sub('', os.path.splitext(os.path.basename(path))[0]).lower()


reals = files(os.path.join(root, 'Real'))
alts = files(os.path.join(root, 'Altered'))
assert reals and alts, f'no images found under {root}/Real and {root}/Altered'
real_by_base = {base_of(p): p for p in reals}
rng = random.Random(a.seed)
query = a.query or rng.choice([p for p in alts if base_of(p) in real_by_base])
true_ref = real_by_base.get(base_of(query))
assert true_ref, f'no real image found for {os.path.basename(query)}'
others = [p for p in reals if p != true_ref]
gallery = [true_ref] + rng.sample(others, min(a.n_gallery, len(others)))
print(f'query: {os.path.basename(query)}\ntrue finger: {os.path.basename(true_ref)}\ngallery: {len(gallery)} references')

SEED = 10_000_000 + a.seed            # seeded damage: the same query always gets the same damage
sift = cv2.SIFT_create(nfeatures=300)
bf = cv2.BFMatcher(cv2.NORM_L2)


def feats(img):
    kp, des = sift.detectAndCompute(img.astype(np.uint8), None)
    return np.float32([k.pt for k in kp]), des


def match(qp, qd, gp, gd, ratio=0.75, thr=3.0):
    """-> (number of ratio-test matches, inliers, inlier mask, matched point pairs, alignment matrix)"""
    if qd is None or gd is None or len(qd) < 2 or len(gd) < 2:
        return 0, 0, None, None, None
    m = [x for x in bf.knnMatch(qd, gd, k=2) if len(x) == 2]
    good = [p for p, q in m if p.distance < ratio * q.distance]
    if len(good) < 3:
        return len(good), 0, None, None, None
    src = np.float32([qp[g.queryIdx] for g in good]); dst = np.float32([gp[g.trainIdx] for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=thr)
    inl = np.zeros(len(good), bool) if inl is None else inl.ravel().astype(bool)
    return len(good), int(inl.sum()), inl, (src, dst), M


_, _, q_p, q_roi = lib.preprocess(query, SEED)          # damaged query
refs = {}
for path in gallery:
    _, _, p, roi2 = lib.preprocess(path, None)
    refs[path] = (p, roi2)

results = {}
for m in a.methods:
    eq = lib.ENHANCERS[m](q_p, q_roi)
    qp, qd = feats(eq)
    rows = []
    for path, (p, roi2) in refs.items():
        er = lib.ENHANCERS[m](p, roi2)
        gp, gd = feats(er)
        n, _, _, _, _ = match(qp, qd, gp, gd)
        rows.append([path, n, er, gp, gd])
    rows.sort(key=lambda r: -r[1])
    best = None
    for path, n, er, gp, gd in rows[:10]:            # RANSAC only on the 10 references with the most matches
        n, k, inl, pair, M = match(qp, qd, gp, gd)
        if best is None or k > best[1]:
            best = (path, k, er, inl, pair, M)
    results[m] = dict(eq=eq, answer=best[0], inliers=best[1], er=best[2], inl=best[3], pair=best[4], M=best[5], rq=q_roi, rr=refs[best[0]][1])
    ok = base_of(best[0]) == base_of(query)
    print(f'{m:12s}: answer = {os.path.basename(best[0])}  inliers = {best[1]}  -> {"CORRECT" if ok else "WRONG"}')


def spread(pts, idx, n):
    """Pick n of the points idx so that they are spread over the fingerprint (farthest-point sampling, always the same result)."""
    idx = list(idx)
    if n <= 0 or len(idx) <= n:
        return idx
    P = np.asarray(pts, float)[idx]
    chosen = [int(np.argmin(((P - P.mean(0)) ** 2).sum(1)))]
    d = ((P - P[chosen[0]]) ** 2).sum(1)
    while len(chosen) < n:
        k = int(np.argmax(d)); chosen.append(k); d = np.minimum(d, ((P - P[k]) ** 2).sum(1))
    return [idx[k] for k in sorted(chosen)]


_K = np.ones((15, 15), np.uint8)


def inside(pts, roi):
    """True for each point (x, y) that lies inside the fingerprint area (the area is shrunk a little, so edge points are left out)."""
    m = cv2.erode(np.asarray(roi, np.uint8), _K) > 0
    P = np.round(np.asarray(pts, float)).astype(int)
    x = np.clip(P[:, 0], 0, m.shape[1] - 1); y = np.clip(P[:, 1], 0, m.shape[0] - 1)
    return m[y, x]


def chosen_matches(r):
    """-> (inlier indices to draw, rejected indices to draw)"""
    if r['pair'] is None:
        return [], []
    src, dst = r['pair']; inl = np.asarray(r['inl'], bool)
    in_r = inside(dst, r['rr'])                             # draw only points that lie on the fingerprint, not on the background or the frame
    ok = inside(src, r['rq']) & in_r
    ins_all = np.where(inl & ok)[0]
    if len(ins_all) < 3:                                    # damaged query area may be unreliable: use the clean reference area only
        ok = in_r; ins_all = np.where(inl & ok)[0]
    if len(ins_all) == 0:                                   # nothing inside: fall back to all inliers
        ins_all = np.where(inl)[0]
    ins = spread(src, ins_all, a.max_lines)
    rej_all = np.where(~inl & ok)[0]
    rej = spread(src, rej_all, max(1, a.max_lines // 3) if a.max_lines > 0 else 0)
    return ins, rej


def shown_note(r):
    ins, _ = chosen_matches(r)
    return f'{len(ins)} of {r["inliers"]}' if len(ins) < r['inliers'] else f'all {r["inliers"]}'


def to_bgr(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def lines_image(r, scale=3, gap=18, head=40):
    A, B = to_bgr(r['eq']), to_bgr(r['er'])
    h = max(A.shape[0], B.shape[0]); canvas = np.full((h, A.shape[1] + gap + B.shape[1], 3), 255, np.uint8)
    canvas[:A.shape[0], :A.shape[1]] = A; canvas[:B.shape[0], A.shape[1] + gap:] = B
    off = A.shape[1] + gap                                         # x offset of the right image
    canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    BLUE, RED, WHITE = (235, 111, 31), (38, 34, 207), (255, 255, 255)   # BGR
    if r['pair'] is not None:
        src, dst = r['pair']
        ins, rej = chosen_matches(r)
        order = (rej if a.show_rejected else []) + ins                 # rejected first, inliers on top
        for i in order:
            ok = bool(r['inl'][i]); col = BLUE if ok else RED
            p1 = (int(src[i][0] * scale), int(src[i][1] * scale)); p2 = (int((dst[i][0] + off) * scale), int(dst[i][1] * scale))
            cv2.line(canvas, p1, p2, WHITE, 4, cv2.LINE_AA)           # white outline: the line stays visible on dark and light ridges
            cv2.line(canvas, p1, p2, col, 2, cv2.LINE_AA)
            for c in (p1, p2):
                cv2.circle(canvas, c, 7, WHITE, -1, cv2.LINE_AA); cv2.circle(canvas, c, 5, col, -1, cv2.LINE_AA)
    bar = np.full((head, canvas.shape[1], 3), 255, np.uint8)       # header strip with the two image names
    for txt, cx in (('Enhanced query', A.shape[1] * scale // 2), ('Answer (reference)', (off + B.shape[1] // 2) * scale)):
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(bar, txt, (int(cx - tw / 2), head - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (70, 70, 70), 2, cv2.LINE_AA)
    return cv2.cvtColor(np.vstack([bar, canvas]), cv2.COLOR_BGR2RGB)


# ---- figure ----
BLUE_HEX, GREEN, RED_HEX = '#1f6feb', '#1a7f37', '#cf222e'


def aligned_overlay(r):
    """The enhanced query moved onto the answer image with the RANSAC alignment. Red = query only, cyan = answer only, dark = both agree."""
    if r['M'] is None:
        return None
    h, w = r['er'].shape[:2]
    q = cv2.warpAffine(np.clip(r['eq'], 0, 255).astype(np.uint8), r['M'], (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    ref = np.clip(r['er'], 0, 255).astype(np.uint8)
    return np.dstack([q, ref, ref])


def draw_clean(true_img):
    n = len(a.methods)
    fig = plt.figure(figsize=(12, 3.6 + 4.1 * n))
    gs = fig.add_gridspec(1 + 2 * n, 3, height_ratios=[1.0] + [0.17, 1.2] * n, hspace=0.18, wspace=0.05)
    for j, (img, title) in enumerate([(q_p, 'Damaged query (input)'), (true_img, 'True finger (clean reference)')]):
        ax = fig.add_subplot(gs[0, j]); ax.imshow(img, cmap='gray', vmin=0, vmax=255); ax.set_title(title, fontsize=11); ax.axis('off')
    level = {'0.5': 'Light', '1.0': 'Hard'}.get(str(a.deg_scale), str(a.deg_scale))
    ax = fig.add_subplot(gs[0, 2]); ax.axis('off')
    ax.text(0.0, 0.92, 'Matching setup', fontsize=11, fontweight='bold', va='top')
    ax.text(0.0, 0.78, f'Gallery: {len(gallery)} references\nDamage level: {level}\nSIFT: up to 300 keypoints\nRatio test: 0.75\nRANSAC: 3 px error limit,\n  top 10 references\nAnswer: most inliers',
            fontsize=10, va='top', linespacing=1.6, color='#333333')
    for i, m in enumerate(a.methods):
        r = results[m]; ok = base_of(r['answer']) == base_of(query)
        rejected = 0 if r['inl'] is None else int(len(r['inl']) - r['inliers'])
        h = fig.add_subplot(gs[1 + 2 * i, :]); h.set_facecolor('#f1f3f5'); h.set_xticks([]); h.set_yticks([])
        for sp in h.spines.values():
            sp.set_visible(False)
        h.text(0.01, 0.5, m, fontsize=13, fontweight='bold', va='center', transform=h.transAxes)
        h.text(0.17, 0.5, '\u25cf ' + ('CORRECT' if ok else 'WRONG'), fontsize=13, fontweight='bold', va='center', color=GREEN if ok else RED_HEX, transform=h.transAxes)
        h.text(0.33, 0.5, f'{r["inliers"]} inliers   |   {rejected} rejected   |   answer: {os.path.basename(r["answer"])}', fontsize=10.5, va='center', color='#333333', transform=h.transAxes)
        ax1, ax2, ax3 = [fig.add_subplot(gs[2 + 2 * i, j]) for j in range(3)]
        ax1.imshow(r['eq'], cmap='gray', vmin=0, vmax=255); ax1.set_title('Enhanced query', fontsize=10)
        ax2.imshow(r['er'], cmap='gray', vmin=0, vmax=255); ax2.set_title('Answer (reference)', fontsize=10)
        if r['pair'] is not None:
            src, dst = r['pair']; inl = r['inl']
            ins, _ = chosen_matches(r)
            for ax_, pts in ((ax1, src[ins]), (ax2, dst[ins])):
                ax_.scatter(pts[:, 0], pts[:, 1], s=46, facecolors='none', edgecolors=BLUE_HEX, linewidths=1.4)
        ov = aligned_overlay(r)
        if ov is not None:
            ax3.imshow(ov)
        else:
            ax3.text(0.5, 0.5, 'no alignment found', ha='center', va='center', transform=ax3.transAxes, color='#666666')
        ax3.set_title('Alignment overlay', fontsize=10)
        for ax_ in (ax1, ax2, ax3):
            ax_.axis('off')
    fig.text(0.5, 0.008, 'Blue circles = matched points that agree (inliers; the most spread-out ones are drawn). Overlay: the query is moved onto the answer with the RANSAC alignment. '
             'A dark, sharp overlay means the ridges line up; red and cyan edges mean they do not.', ha='center', fontsize=8, color='#444444')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)
    return fig


def draw_lines(true_img):
    n = len(a.methods)
    fig = plt.figure(figsize=(12, 3.6 + 4.9 * n))
    gs = fig.add_gridspec(1 + 2 * n, 3, height_ratios=[1.0] + [0.17, 1.8] * n, hspace=0.16, wspace=0.05)
    for j, (img, title) in enumerate([(q_p, 'Damaged query (input)'), (true_img, 'True finger (clean reference)')]):
        ax = fig.add_subplot(gs[0, j]); ax.imshow(img, cmap='gray', vmin=0, vmax=255); ax.set_title(title, fontsize=11); ax.axis('off')
    level = {'0.5': 'Light', '1.0': 'Hard'}.get(str(a.deg_scale), str(a.deg_scale))
    ax = fig.add_subplot(gs[0, 2]); ax.axis('off')
    ax.text(0.0, 0.92, 'Matching setup', fontsize=11, fontweight='bold', va='top')
    ax.text(0.0, 0.78, f'Gallery: {len(gallery)} references\nDamage level: {level}\nSIFT: up to 300 keypoints\nRatio test: 0.75\nRANSAC: 3 px error limit,\n  top 10 references\nAnswer: most inliers',
            fontsize=10, va='top', linespacing=1.6, color='#333333')
    for i, m in enumerate(a.methods):
        r = results[m]; ok = base_of(r['answer']) == base_of(query)
        rejected = 0 if r['inl'] is None else int(len(r['inl']) - r['inliers'])
        h = fig.add_subplot(gs[1 + 2 * i, :]); h.set_facecolor('#f1f3f5'); h.set_xticks([]); h.set_yticks([])
        for sp in h.spines.values():
            sp.set_visible(False)
        h.text(0.01, 0.5, m, fontsize=13, fontweight='bold', va='center', transform=h.transAxes)
        h.text(0.17, 0.5, '\u25cf ' + ('CORRECT' if ok else 'WRONG'), fontsize=13, fontweight='bold', va='center', color=GREEN if ok else RED_HEX, transform=h.transAxes)
        h.text(0.33, 0.5, f'{r["inliers"]} inliers   |   {rejected} rejected   |   answer: {os.path.basename(r["answer"])}', fontsize=10.5, va='center', color='#333333', transform=h.transAxes)
        ax = fig.add_subplot(gs[2 + 2 * i, :]); ax.imshow(lines_image(r)); ax.axis('off')
    fig.text(0.5, 0.008, 'Blue lines join the points that match in both images (inliers: they agree on one rotation and shift). Drawn: ' + ' / '.join(f'{m} {shown_note(results[m])} inliers' for m in a.methods) + '.' + (' Red lines = some of the matches rejected by RANSAC.' if a.show_rejected else ' Rejected matches are counted above but not drawn.'),
             ha='center', fontsize=8.5, color='#444444')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03)
    return fig


def draw_paper(true_img):
    """Publication-style figure: white background, serif font, vector match lines (blue = inliers, red = rejected by RANSAC)."""
    from matplotlib.patches import ConnectionPatch
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'], 'axes.titleweight': 'normal'})
    n = len(a.methods)
    fig = plt.figure(figsize=(7.4, 2.9 + 3.35 * n))
    gs = fig.add_gridspec(1 + n, 4, height_ratios=[0.85] + [1.2] * n, hspace=0.22, wspace=0.05)
    for col, img, title in ((1, q_p, '(a) Damaged query'), (2, true_img, '(b) True finger')):
        ax = fig.add_subplot(gs[0, col]); ax.imshow(img, cmap='gray', vmin=0, vmax=255); ax.set_title(title, fontsize=9, loc='left'); ax.axis('off')
    for i, m in enumerate(a.methods):
        r = results[m]; ok = base_of(r['answer']) == base_of(query)
        rejected = 0 if r['inl'] is None else int(len(r['inl']) - r['inliers'])
        axL = fig.add_subplot(gs[1 + i, 0:2]); axR = fig.add_subplot(gs[1 + i, 2:4])
        axL.imshow(r['eq'], cmap='gray', vmin=0, vmax=255); axR.imshow(r['er'], cmap='gray', vmin=0, vmax=255)
        axL.axis('off'); axR.axis('off')
        label = m.replace('_', ' + ').replace('bilat + clahe', 'Bilateral + CLAHE').replace('original', 'Original')
        axL.set_title(f'({chr(99 + i)}) {label}', fontsize=9, loc='left', pad=6)
        axR.set_title(('Correct' if ok else 'Wrong') + f': {r["inliers"]} inliers, {rejected} rejected, {shown_note(r)} drawn', fontsize=8, loc='right', pad=6,
                      color=GREEN if ok else RED_HEX)
        if r['pair'] is not None:
            src, dst = r['pair']; inl = r['inl']
            ins, rej = chosen_matches(r)
            order = rej + ins
            for j in order:
                good = bool(inl[j])
                con = ConnectionPatch(xyA=tuple(src[j]), xyB=tuple(dst[j]), coordsA='data', coordsB='data', axesA=axL, axesB=axR,
                                      color=BLUE_HEX if good else RED_HEX, lw=0.9 if good else 0.6, alpha=0.95 if good else 0.55, zorder=3 if good else 2)
                fig.add_artist(con)
                for ax_, pt in ((axL, src[j]), (axR, dst[j])):
                    ax_.plot(pt[0], pt[1], 'o', ms=2.6, mfc=BLUE_HEX if good else RED_HEX, mec='white', mew=0.4, alpha=0.95 if good else 0.6, zorder=4)
    fig.legend(handles=[Line2D([0], [0], color=BLUE_HEX, lw=1.4, label='inlier (agrees with the RANSAC alignment)'),
                        Line2D([0], [0], color=RED_HEX, lw=1.0, alpha=0.7, label='rejected by RANSAC')],
               loc='lower center', ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.965, bottom=0.05)
    return fig


true_img = lib.preprocess(true_ref, None)[2]
fig = {'clean': draw_clean, 'paper': draw_paper}.get(a.style, draw_lines)(true_img)
if a.style == 'paper':
    fig.savefig(a.save, dpi=300); fig.savefig(os.path.splitext(a.save)[0] + '.pdf')
    print('also saved', os.path.splitext(a.save)[0] + '.pdf')
else:
    fig.savefig(a.save, dpi=130)
print('saved', a.save)
try:
    from IPython.display import Image, display
    display(Image(a.save))
except Exception:
    pass
