"""Region-level evidence maps for each artifact type (heuristic localisation; separate from the image-level classifier).

Everything is computed in the rotated sensor frame used by features.extract() (rows = along-track,
cols = across-track, cropped to the valid footprint). Coordinates returned are full-resolution pixels in
that cropped frame; `M` (original -> rotated) and `crop` map them back to the original TCI.

  striping          (nr, nc)    tiles of TILE x TILE px: persistence of high-passed column / row profiles
                                between 4 sub-blocks of the tile (fixed-pattern stripes repeat, scene texture does not)
  fpa_norm          (nb, nseam) along-track blocks of BLK px at each NCCM seam: chroma step across the seam
                                divided by the image's median step at control positions inside NCCMs
  flattening        (nnccm,)    range of the persistent (median along-track) low-frequency across-track brightness
                                profile inside each NCCM; flattening_x = across-track span of its largest deviation
  act_color_banding (nw, nnccm) 1024-px along-track windows (step 512) x NCCM: along-track / across-track
                                band-passed chroma variation (same measure as the band_rel classifier feature)
  isofit_red/_sat   (nr, nc)    tiles: red-channel floor (p5) and saturation p90 (scene-wide "synthetic" look)
"""
import sys, numpy as np, cv2
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from geometry import valid_mask, estimate_angle, rotate, seams as find_seams
from features import nccm_bounds, profile_band
from scipy.ndimage import uniform_filter1d

TILE = 512          # full-res tile for striping / isofit
SC = 8              # 1/8 resolution for colour / profile maps
BLK = 32            # 1/8-res rows per fpa block   (256 full-res px)


def _rowcorr(A):
    """A: (..., k, n) profiles -> mean pairwise correlation over the k profiles."""
    A = A - A.mean(-1, keepdims=True); A = A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-6)
    C = np.einsum("...in,...jn->...ij", A, A); k = A.shape[-2]
    return (C.sum((-1, -2)) - k) / (k * (k - 1))


def striping_map(G, mf):
    H, W = G.shape; nr, nc = H // TILE, W // TILE
    g = G[:nr * TILE, :nc * TILE]
    ok = mf[:nr * TILE:32, :nc * TILE:32].reshape(nr, TILE // 32, nc, TILE // 32).all((1, 3))
    # vertical (column) stripes: 4 row-sub-blocks x 512-sample column profile
    v = g.reshape(nr, 4, TILE // 4, nc, TILE).mean(2).transpose(0, 2, 1, 3)        # nr, nc, 4, 512
    v = v - uniform_filter1d(v, 7, axis=-1, mode="nearest")
    # horizontal (row) stripes: 4 col-sub-blocks x 512-sample row profile
    h = g.reshape(nr, TILE, nc, 4, TILE // 4).mean(4).transpose(0, 2, 3, 1)        # nr, nc, 4, 512
    h = h - uniform_filter1d(h, 7, axis=-1, mode="nearest")
    pv, ph = _rowcorr(v), _rowcorr(h)
    s = np.where(ok, np.maximum(pv, ph), np.nan).astype(np.float32)
    def tail(A):          # fraction of samples of the tile-mean profile beyond 4 robust sigmas (isolated strong stripes)
        m = A.mean(-2); q1, q3 = np.percentile(m, [25, 75], axis=-1); sd = (q3 - q1)[..., None] / 1.349 + 1e-6
        return (np.abs(m - np.median(m, -1, keepdims=True)) > 4 * sd).mean(-1)
    k = np.where(ok, np.maximum(tail(v), tail(h)), np.nan).astype(np.float32)
    return s, np.where(ok, pv >= ph, False), k


def region_scores(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); del bgr
    H0, W0 = rgb.shape[:2]
    small = cv2.resize(rgb, (W0 // 8, H0 // 8), interpolation=cv2.INTER_AREA)
    ang = estimate_angle(valid_mask(small))
    rot, M = rotate(rgb, ang, cv2.INTER_LINEAR); del rgb
    mf = cv2.erode((rot.max(2) > 8).astype(np.uint8), np.ones((33, 33), np.uint8)) > 0
    ys, xs = np.where(mf[::8, ::8]); cy0, cy1, cx0, cx1 = ys.min() * 8, ys.max() * 8 + 8, xs.min() * 8, xs.max() * 8 + 8
    rot = rot[cy0:cy1, cx0:cx1]; mf = mf[cy0:cy1, cx0:cx1]
    H, Wd = mf.shape
    stri, stri_vert, stri_tail = striping_map(rot.mean(2, dtype=np.float32), mf)
    S = cv2.resize(rot, (Wd // SC, H // SC), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mf.astype(np.uint8), (S.shape[1], S.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    del rot, mf
    Sf = S.astype(np.float32); gray = Sf.mean(2); tot = Sf.sum(2) + 1e-3; cr, cb = Sf[..., 0] / tot, Sf[..., 2] / tot
    cols = np.where(ms.sum(0) > 0.2 * ms.sum(0).max())[0]; sx0, sx1 = int(cols[0]), int(cols[-1])
    sm, _ = find_seams(ms.astype(np.uint8)); n, bounds = nccm_bounds(sx0, sx1, sm)
    bounds = [int(b) for b in bounds]; seams_x = bounds[1:-1]
    hs = S.shape[0]

    # ---------------- isofit colour: per tile red floor and saturation
    T8 = TILE // SC; nr, nc = stri.shape
    sat = cv2.cvtColor(S, cv2.COLOR_RGB2HSV_FULL)[..., 1].astype(np.float32) / 255
    iso_r = np.full((nr, nc), np.nan, np.float32); iso_s = np.full((nr, nc), np.nan, np.float32)
    for i in range(nr):
        for j in range(nc):
            mm = ms[i * T8:(i + 1) * T8, j * T8:(j + 1) * T8]
            if mm.mean() > 0.75:
                iso_r[i, j] = np.percentile(Sf[i * T8:(i + 1) * T8, j * T8:(j + 1) * T8, 0][mm], 5)
                iso_s[i, j] = np.percentile(sat[i * T8:(i + 1) * T8, j * T8:(j + 1) * T8][mm], 90)

    # ---------------- FPA norm: chroma step across seams vs. control positions inside NCCMs
    def steps(x, w=12, gap=2):
        out = np.full(hs // BLK, np.nan, np.float32)
        if x - gap - w < 0 or x + gap + w >= S.shape[1]: return out
        Ls, Rs = slice(x - gap - w, x - gap), slice(x + gap, x + gap + w)
        ok = ms[:, Ls].all(1) & ms[:, Rs].all(1)
        for b in range(hs // BLK):
            rr = np.where(ok[b * BLK:(b + 1) * BLK])[0] + b * BLK
            if len(rr) >= BLK // 2:
                out[b] = max(abs(ch[rr, Ls].mean() - ch[rr, Rs].mean()) for ch in (cr, cb))
        return out
    seam_steps = np.stack([steps(x) for x in seams_x], 1) if seams_x else np.zeros((hs // BLK, 0), np.float32)
    ctl = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        for fr in (0.3, 0.5, 0.7): ctl.append(steps(int(a + fr * (b - a))))
    ctl = np.concatenate(ctl); ctl_med = float(np.nanmedian(ctl)) if np.isfinite(ctl).any() else np.nan
    fpa = seam_steps / (ctl_med + 1e-4)

    # ---------------- flattening: persistent low-frequency across-track brightness profile P(x)
    #  P = median over 16-row blocks of the block's across-track profile / its median; smoothed to ~1/20 swath.
    x0s, x1s = bounds[0], bounds[-1]; A = []
    for r0 in range(0, hs - 16, 16):
        mm = ms[r0:r0 + 16, x0s:x1s]; ok = mm.mean(0) > 0.9
        if ok.sum() < 0.3 * (x1s - x0s): continue
        p = np.where(ok, np.nanmean(np.where(mm, gray[r0:r0 + 16, x0s:x1s], np.nan), 0), np.nan); A.append(p / (np.nanmedian(p) + 1) - 1)
    P = np.full(x1s - x0s, np.nan, np.float32); flat = np.full(n, np.nan, np.float32); flat_x = [None] * n
    if len(A) >= 5:
        A = np.array(A); P = np.nanmedian(A, 0); P[np.isfinite(A).sum(0) < 5] = np.nan
        okp = np.isfinite(P); sm = uniform_filter1d(np.where(okp, P, np.nanmedian(P)), max(5, len(P) // 20))
        for k, (a_, b_) in enumerate(zip(bounds[:-1], bounds[1:])):
            sl = slice(a_ - x0s + 4, b_ - x0s - 4); seg, okk = sm[sl], okp[sl]
            if okk.sum() > 30:
                flat[k] = np.ptp(seg[okk])
                # across-track span holding the largest deviation from the NCCM's median level
                dev = np.abs(seg - np.median(seg[okk])); hi = np.where(okk & (dev >= 0.5 * dev[okk].max()))[0]
                flat_x[k] = ((a_ + 4 + hi.min()) * SC, (a_ + 4 + hi.max() + 1) * SC)
    # ---------------- act colour banding: along-track vs across-track chroma variation (band_rel) per window x NCCM
    nw = max(1, (hs - 128) // 64 + 1)
    band = np.full((nw, n), np.nan, np.float32)
    for k, (a_, b_) in enumerate(zip(bounds[:-1], bounds[1:])):
        a_, b_ = a_ + 3, b_ - 3
        if b_ - a_ < 40: continue
        for i in range(nw):
            r0 = i * 64; rws = ms[r0:r0 + 128, a_:b_].all(1)
            if rws.sum() < 100: continue
            v = []
            for ch in (cr, cb):
                sub = ch[r0:r0 + 128, a_:b_][rws]
                v.append(np.std(profile_band(sub.mean(1), 3, 40)) / (np.std(profile_band(sub.mean(0), 3, 40)) + 1e-5))
            band[i, k] = max(v)

    return dict(angle=ang, M=M, crop=(cx0, cy0), orig=(W0, H0), shape=(H, Wd),
                tile=TILE, blk=BLK * SC, band_step=64 * SC, band_len=128 * SC,
                bounds_full=[b * SC for b in bounds], seams_full=[x * SC for x in seams_x], swath_full=(sx0 * SC, sx1 * SC),
                striping=stri, striping_vertical=stri_vert, striping_tail=stri_tail, isofit_red=iso_r, isofit_sat=iso_s,
                fpa_norm=fpa, fpa_ctl=ctl_med, flattening=flat, flattening_x=flat_x, flattening_profile=P, act_color_banding=band)
