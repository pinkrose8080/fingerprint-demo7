"""Shared functions: parsing, preprocessing, enhancement, quality, SIFT."""
import os, re
import numpy as np, cv2

DATA = os.environ.get('FP_DATA', '')          # folder that contains Real/ and Altered/
OUT = os.environ.get('FP_OUT', '.')
SEG = os.environ.get('FP_SEG', '1') == '1'     # 0 = ablation without segmentation
DEGSCALE = float(os.environ.get('FP_DEGSCALE', '1.0'))   # 1.0 = the Hard protocol; <1 = lighter degradation (extra protocol)
cv2.setNumThreads(1)

_pat = re.compile(r'^(\d+)__([MF])_(Left|Right)_(\w+?)_finger(?:_(CR|Obl|Zcut))?$')

def parse(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = _pat.match(stem)
    if not m:
        raise ValueError(path)
    sid, g, hand, finger, alt = m.groups()
    return dict(sid=int(sid), base=f"{sid}__{g}_{hand}_{finger}_finger", alt=alt or '')

# ---------------- 5.1 Preprocessing ----------------
def load_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)          # grayscale

def denoise(img):
    return cv2.GaussianBlur(img, (3, 3), 0.8)               # noise reduction

def normalize(img):
    f = img.astype(np.float32)
    f = (f - f.mean()) / (f.std() + 1e-6)                   # z-score normalisation
    return np.clip(f * 64 + 128, 0, 255).astype(np.uint8)

def upscale(img, k=2):
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)  # resize (images are only ~96x103)

# ---------------- 6.3 Segmentation (Otsu + morphology) ----------------
def segment(gray, blk=8, margin=9):
    """Fingerprint ROI: Otsu threshold on the local-variance (texture) map, then morphological
    closing/opening, hole filling and largest connected component."""
    if not SEG:   # ablation: whole image (minus the frame margin) is the "ROI"
        m = np.zeros(gray.shape, bool); m[margin:-margin, margin:-margin] = True
        return m
    f = gray.astype(np.float32)
    mu = cv2.blur(f, (blk, blk))
    sd = np.sqrt(np.maximum(cv2.blur(f * f, (blk, blk)) - mu * mu, 0))
    sd[:margin] = 0; sd[-margin:] = 0; sd[:, :margin] = 0; sd[:, -margin:] = 0      # ignore the image frame
    sd = cv2.GaussianBlur(sd, (0, 0), 2)
    sd8 = np.clip(sd / (np.percentile(sd, 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(sd8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)           # Otsu
    k = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k(11))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k(7))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    inv = 255 - m                                                                      # fill holes
    ff = inv.copy(); h, w = ff.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 0)
    m = m | ff
    m = cv2.dilate(m, k(13))        # dilation recovers faint boundary ridges that Otsu cuts off
    return m > 0

def up_mask(roi, k=2):
    return cv2.resize(roi.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) > 0

def preprocess(path, deg_idx=None):
    """grayscale -> denoise -> segmentation (ROI) -> normalise inside ROI -> resize.
    Returns (denoised image, ROI mask [orig size], processed image [x2], ROI mask [x2])."""
    raw = load_gray(path)
    if deg_idx is not None:
        raw, _ = degrade(raw, deg_idx)
    g = denoise(raw)
    roi = segment(g)
    f = g.astype(np.float32)
    if roi.sum() > 50:
        mean, std = f[roi].mean(), f[roi].std()
    else:
        mean, std = f.mean(), f.std()
    out = np.clip((f - mean) / (std + 1e-6) * 64 + 128, 0, 255)
    return g, roi, upscale(out.astype(np.uint8)), up_mask(roi)

# ---------------- orientation helpers ----------------
def orientation_field(img, blk):
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gxx, gyy, gxy = gx * gx, gy * gy, gx * gy
    k = (blk, blk)
    Sxx = cv2.boxFilter(gxx, -1, k, normalize=False)
    Syy = cv2.boxFilter(gyy, -1, k, normalize=False)
    Sxy = cv2.boxFilter(gxy, -1, k, normalize=False)
    theta = 0.5 * np.arctan2(2 * Sxy, Sxx - Syy)             # dominant gradient direction (across ridges)
    coh = np.sqrt((Sxx - Syy) ** 2 + 4 * Sxy ** 2) / (Sxx + Syy + 1e-6)
    return theta, coh

# ---------------- 5.2 Enhancement ----------------
def enh_original(img, roi=None):
    return img

_clahe = None
def enh_clahe(img, roi=None):
    global _clahe
    if _clahe is None:
        _clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return _clahe.apply(img)

_bank = {}
def _gabor_bank(period, n=16):
    key = round(period, 1)
    if key not in _bank:
        _bank[key] = [cv2.getGaborKernel((21, 21), 4.0, np.pi * i / n, period, 1.0, 0, ktype=cv2.CV_32F)
                      for i in range(n)]
    return _bank[key]

def ridge_period(img):
    """Dominant ridge period (pixels) from the radial power spectrum."""
    f = img.astype(np.float32) - img.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(f))) ** 2
    h, w = F.shape
    yy, xx = np.indices(F.shape)
    r = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)         # cycles / pixel
    sel = (r > 1 / 18) & (r < 1 / 6)                         # period 6..18 px
    if not sel.any():
        return 10.0
    ri, Fi = r[sel], F[sel]
    bins = np.linspace(1 / 18, 1 / 6, 25)
    idx = np.digitize(ri, bins)
    prof = np.array([Fi[idx == b].mean() if (idx == b).any() else 0 for b in range(1, 25)])
    fr = (bins[:-1] + bins[1:])[np.argmax(prof)] / 2
    return float(np.clip(1 / fr, 7, 14))

def enh_gabor(img, roi=None, n=16, blk=16):
    theta, _ = orientation_field(img, blk)
    # smooth orientation field (double-angle averaging)
    c = cv2.GaussianBlur(np.cos(2 * theta), (0, 0), 6)
    s = cv2.GaussianBlur(np.sin(2 * theta), (0, 0), 6)
    th = 0.5 * np.arctan2(s, c)
    th = np.mod(th, np.pi)
    period = ridge_period(img)
    bank = _gabor_bank(period, n)
    f = img.astype(np.float32) - 128
    resp = np.stack([cv2.filter2D(f, cv2.CV_32F, k) for k in bank])
    bin_ = np.clip(np.round(th / (np.pi / n)).astype(int) % n, 0, n - 1)
    out = np.take_along_axis(resp, bin_[None], 0)[0]
    # foreground = segmented ROI (slightly eroded)
    mask = cv2.erode(roi.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    out = np.where(mask, out, 0)
    o = out[mask] if mask.any() else out
    sc = 60.0 / (o.std() + 1e-6)
    return np.clip(out * sc + 128, 0, 255).astype(np.uint8)

# ---- candidate 4th enhancement methods (evaluated on VALIDATION only; not part of the main E1-E4 runs) ----
def _clahe_apply(img):
    return enh_clahe(img)

def enh_nlm_clahe(img, roi=None):
    """Non-local-means denoising, then CLAHE (aimed at the noise part of the Hard degradation)."""
    return _clahe_apply(cv2.fastNlMeansDenoising(img, None, 12, 7, 21))

def enh_bilat_clahe(img, roi=None):
    """Edge-preserving bilateral smoothing, then CLAHE."""
    return _clahe_apply(cv2.bilateralFilter(img, 9, 50, 7))

def enh_bilateral(img, roi=None):
    """Ablation: the bilateral filter alone (no CLAHE) - to see which half of Bilateral+CLAHE does the work."""
    return cv2.bilateralFilter(img, 9, 50, 7)

def enh_bilat_unsharp(img, roi=None):
    """Candidate (validation only): bilateral smoothing first, then unsharp masking (smooth away noise, then sharpen ridges)."""
    return enh_unsharp(cv2.bilateralFilter(img, 9, 50, 7))

def enh_unsharp(img, roi=None):
    """Unsharp mask: strengthens ridge edges that blur removed (aimed at the blur part of the degradation)."""
    return cv2.addWeighted(img, 1.8, cv2.GaussianBlur(img, (0, 0), 4), -0.8, 0)

ENHANCERS = {'original': enh_original, 'clahe': enh_clahe, 'gabor': enh_gabor,
             'nlm_clahe': enh_nlm_clahe, 'bilat_clahe': enh_bilat_clahe, 'unsharp': enh_unsharp,
             'bilateral': enh_bilateral, 'bilat_unsharp': enh_bilat_unsharp}

# ---------------- 5.3 Quality assessment ----------------
def quality(gray, roi, blk=8):
    """Contrast, Variance, Ridge visibility measured inside the segmented ROI, on the denoised image
    (before normalisation / enhancement).
    contrast : std of grey levels over textured ROI blocks
    variance : mean local (block) variance over the whole ROI -> drops when areas are blank/obliterated
    ridge    : mean orientation coherence over textured ROI blocks (clarity/consistency of ridge flow)"""
    f = gray.astype(np.float32)
    mu = cv2.blur(f, (blk, blk))
    vloc = np.maximum(cv2.blur(f * f, (blk, blk)) - mu * mu, 0)
    fg = roi & (np.sqrt(vloc) > 12)
    if roi.sum() < 50 or fg.sum() < 50:
        return dict(contrast=0.0, variance=0.0, ridge=0.0, fg=0.0)
    _, coh = orientation_field(gray, 9)
    return dict(contrast=float(f[fg].std() / 128.0), variance=float(vloc[roi].mean() / 255.0 ** 2),
                ridge=float(coh[fg].mean()), fg=float(roi.mean()))

# ---------------- SIFT ----------------
_sift = None
def sift_features(img, roi=None):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=0.03, edgeThreshold=12)
    mask = None
    if roi is not None:
        mask = (cv2.erode(roi.astype(np.uint8), np.ones((3, 3), np.uint8)) * 255)
    kp, des = _sift.detectAndCompute(img, mask)
    if des is None or len(kp) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    pts = np.array([k.pt for k in kp], np.float32)
    return pts, np.clip(np.round(des), 0, 255).astype(np.uint8)

# ---------------- Hard protocol: synthetic degradation of QUERY images only ----------------
DEG = dict(alpha=(1.0, 0.35), blur=(0.5, 2.0), noise=(8.0, 38.0))   # (mild, severe) endpoints
def degrade(gray, idx):
    """Random-severity degradation (contrast loss + blur + Gaussian noise). Severity s ~ U(0,1) per image,
    seeded by the image index so results are reproducible."""
    rng = np.random.RandomState(1000 + int(idx))
    s = rng.uniform(0, 1) * DEGSCALE
    lerp = lambda ab: ab[0] + (ab[1] - ab[0]) * s
    f = gray.astype(np.float32)
    f = 128 + (f - 128) * lerp(DEG['alpha'])
    f = cv2.GaussianBlur(f, (0, 0), lerp(DEG['blur']))
    f = f + rng.normal(0, lerp(DEG['noise']), f.shape)
    return np.clip(f, 0, 255).astype(np.uint8), s


# ================= workers (kept here so that spawned processes can import them) =================
import time as _time
def extract_worker(args):
    i, path, method, hard = args
    g, roi, p, roi2 = preprocess(path, i if hard else None)
    t0 = _time.perf_counter(); e = ENHANCERS[method](p, roi2); t1 = _time.perf_counter()
    pts, des = sift_features(e, roi2)
    q = quality(g, roi) if method == 'original' else {}
    return i, pts, des, q, (t1 - t0) * 1000.0

_M = {}
def match_init(featdir, gal_rows, bases, ratio=0.75, topk=10, rth=3.0, rs=0):
    _M['rs'] = int(rs)          # 1 = RootSIFT (L1-normalise then square root); 0 = plain SIFT (the main-run default)
    rows = np.load(f'{featdir}/rows.npy'); off = np.load(f'{featdir}/offsets.npy')
    _M['pts'] = np.load(f'{featdir}/pts.npy', mmap_mode='r'); _M['des'] = np.load(f'{featdir}/des.npy', mmap_mode='r')
    _M['off'] = off; _M['pos'] = {int(r): k for k, r in enumerate(rows)}
    _M['G'] = [feat_of(r) for r in gal_rows]; _M['gbase'] = [bases[r] for r in gal_rows]
    _M['bases'] = bases; _M['cfg'] = (ratio, topk, rth)
    _M['bf'] = cv2.BFMatcher(cv2.NORM_L2)

def feat_of(r):
    k = _M['pos'][int(r)]; a, b = _M['off'][k], _M['off'][k + 1]
    d = np.array(_M['des'][a:b]).astype(np.float32)
    if _M.get('rs'):
        d = np.sqrt(d / (d.sum(axis=1, keepdims=True) + 1e-7))
    return np.array(_M['pts'][a:b]), d

def match_run(qi):
    ratio, topk, rth = _M['cfg']; G = _M['G']; bf = _M['bf']; t0 = _time.perf_counter()
    qp, qd = feat_of(qi)
    cnt = np.zeros(len(G), int); goods = [None] * len(G)
    if len(qd) >= 2:
        for j, (gp, gd) in enumerate(G):
            if len(gd) < 2: continue
            m = bf.knnMatch(qd, gd, k=2)
            good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
            cnt[j] = len(good); goods[j] = good
    score = np.zeros(len(G), int)
    for j in np.argsort(-cnt)[:topk]:
        if cnt[j] >= 3:
            src = np.float32([qp[m.queryIdx] for m in goods[j]]); dst = np.float32([G[j][0][m.trainIdx] for m in goods[j]])
            _, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=rth)
            score[j] = int(inl.sum()) if inl is not None else 0
    best = np.lexsort((-cnt, -score))[0]; pb = _M['gbase'][best]; qb = _M['bases'][qi]
    return dict(qi=qi, pred_base=pb, score=int(score[best]), nmatch=int(cnt[best]), correct=bool(pb == qb),
                sid_correct=bool(pb.split('__')[0] == qb.split('__')[0]), t=_time.perf_counter() - t0)
