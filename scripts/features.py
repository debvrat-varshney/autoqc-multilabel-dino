"""Hand-crafted, physically motivated TCI artifact features.
Frame convention after rotation: rows = along-track (time), columns = across-track (detector elements).
"""
import numpy as np, cv2, sys
from scipy.ndimage import median_filter, uniform_filter1d
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from geometry import valid_mask, estimate_angle, rotate, seams as find_seams

NCCM_SMALL_W = 265.0   # approx width of one NCCM at 1/8 resolution (px)

def runs(b):
    """(start, end) of True runs in boolean 1-D array."""
    d = np.diff(np.r_[0, b.astype(np.int8), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

def hp1d(p, k):
    """high-pass: remove a running mean of width k (keeps 1-3 px stripes)."""
    return p - uniform_filter1d(p, k, mode="nearest")

def rstd(x):
    """robust std from the inter-quartile range."""
    x = x[np.isfinite(x)]
    if x.size <= 8: return np.nan
    q1, q3 = np.percentile(x, [25, 75]); return float((q3 - q1) / 1.349)

def nancorr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 64: return np.nan
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan

def q(x, p):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else np.nan

# ---------------------------------------------------------------- striping (full res)
def directional_profiles(G, M, B=256, axis=0, hpk=7):
    """axis=0: column profiles in row-blocks (vertical/along-track stripes).
       axis=1: row profiles in column-blocks (horizontal/across-track stripes).
       Returns list of (hp_profile with NaN where invalid, block_texture)."""
    if axis == 1: G, M = G.T, M.T
    out = []
    for r0 in range(0, G.shape[0] - B + 1, B):
        g, m = G[r0:r0 + B], M[r0:r0 + B]
        full = m.all(0)
        if full.sum() < 256: continue
        prof = np.full(G.shape[1], np.nan, np.float32)
        tex = []
        for a, b in runs(full):
            if b - a < 128: continue
            seg = g[:, a:b].mean(0)
            prof[a:b] = hp1d(seg, hpk)
            # pixel-level texture: robust std of horizontal first differences
            tex.append(np.median(np.abs(np.diff(g[::8, a:b], axis=1))))
        if np.isfinite(prof).sum() >= 256:
            out.append((prof, float(np.mean(tex)), float(np.nanmean(g[:, full]))))
    return out

def striping_feats(G, M, prefix):
    f = {}
    for axis, name in ((0, "col"), (1, "row")):
        P = directional_profiles(G, M, axis=axis)
        if len(P) < 3:
            for k in ("amp_med", "amp_p90", "amp_rel_med", "amp_rel_p90", "amp_lowtex", "corr1", "corr4", "corr_lowtex", "kurt"):
                f[f"{prefix}{name}_{k}"] = np.nan
            continue
        amp = np.array([rstd(p) for p, _, _ in P]); tex = np.array([t for _, t, _ in P])
        mean = np.array([mu for _, _, mu in P])
        rel = amp / (tex + 1.0)   # stripe amplitude relative to local pixel texture
        f[f"{prefix}{name}_amp_med"] = q(amp, 50); f[f"{prefix}{name}_amp_p90"] = q(amp, 90)
        f[f"{prefix}{name}_amp_rel_med"] = q(rel, 50); f[f"{prefix}{name}_amp_rel_p90"] = q(rel, 90)
        low = tex <= np.percentile(tex, 33)
        f[f"{prefix}{name}_amp_lowtex"] = q(amp[low], 50)
        # persistence: systematic detector stripes repeat between blocks, scene texture does not
        c1 = [nancorr(P[i][0], P[i + 1][0]) for i in range(len(P) - 1)]
        c4 = [nancorr(P[i][0], P[i + 4][0]) for i in range(len(P) - 4)]
        f[f"{prefix}{name}_corr1"] = q(c1, 50); f[f"{prefix}{name}_corr4"] = q(c4, 50) if c4 else np.nan
        cl = [nancorr(P[i][0], P[i + 1][0]) for i in range(len(P) - 1) if low[i] and low[i + 1]]
        f[f"{prefix}{name}_corr_lowtex"] = q(cl, 50) if cl else np.nan
        # heavy tails = a few strong isolated stripes
        allp = np.concatenate([p[np.isfinite(p)] for p, _, _ in P]); s = rstd(allp)
        f[f"{prefix}{name}_kurt"] = float(np.mean(np.abs(allp) > 4 * s)) if s > 0 else np.nan
    for k in ("amp_med", "amp_rel_med", "corr1", "corr4"):
        a, b = f.get(f"{prefix}col_{k}"), f.get(f"{prefix}row_{k}")
        f[f"{prefix}colrow_{k}_diff"] = (a - b) if (a is not None and b is not None) else np.nan
    return f

def fft_orientation_feats(G, M, tile=512, max_tiles=48, rng=None):
    """Directional high-frequency energy in tiles: stray (non-axis) streaks + axis stripes."""
    rng = rng or np.random.default_rng(0)
    H, Wd = G.shape; cand = []
    for r in range(0, H - tile, tile // 2):
        for c in range(0, Wd - tile, tile // 2):
            if M[r:r + tile:16, c:c + tile:16].all(): cand.append((r, c))
    if not cand: return {k: np.nan for k in ("fft_aniso_med", "fft_aniso_p90", "fft_offaxis_frac", "fft_axis0_med", "fft_axis90_med", "fft_hf_energy")}
    if len(cand) > max_tiles: cand = [cand[i] for i in rng.choice(len(cand), max_tiles, replace=False)]
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    fy = np.fft.fftfreq(tile)[:, None]; fx = np.fft.fftfreq(tile)[None, :]
    rad = np.hypot(fy, fx); ang = (np.degrees(np.arctan2(fy, fx)) % 180)
    ann = (rad > 0.08) & (rad < 0.45); nb = 60
    bins = (ang[ann] / (180 / nb)).astype(int) % nb
    aniso, offaxis, ax0, ax90, hfe = [], [], [], [], []
    for r, c in cand:
        t = G[r:r + tile, c:c + tile].astype(np.float32); t = (t - t.mean()) * win
        P = np.abs(np.fft.fft2(t)) ** 2
        h = np.bincount(bins, weights=P[ann], minlength=nb); med = np.median(h) + 1e-9
        a = h / med; aniso.append(a.max())
        k = np.argmax(a); deg = k * 3
        # spectral line at angle 0 deg (fx axis) = vertical stripes; 90 deg = horizontal stripes
        ax0.append(max(a[0], a[-1], a[1])); ax90.append(a[nb // 2 - 1:nb // 2 + 2].max())
        offaxis.append(float(a.max() > 4 and min(deg % 90, 90 - deg % 90) > 6))
        hfe.append(P[ann].sum() / (P.sum() + 1e-9))
    return {"fft_aniso_med": q(aniso, 50), "fft_aniso_p90": q(aniso, 90), "fft_offaxis_frac": float(np.mean(offaxis)),
            "fft_axis0_med": q(ax0, 50), "fft_axis90_med": q(ax90, 50), "fft_hf_energy": q(hfe, 50)}

# ---------------------------------------------------------------- low-res colour / gradient features
def nccm_bounds(x0, x1, seams_small):
    width = x1 - x0; n = int(np.clip(round(width / NCCM_SMALL_W), 1, 4))
    default = {1: [], 2: [0.5], 3: [0.34, 0.67], 4: [0.26, 0.50, 0.75]}[n]   # median detected seam fractions
    pos = [x0 + width * fr for fr in default]
    snapped = []
    for p in pos:
        near = [s for s in seams_small if abs(s - p) < 0.035 * width]
        snapped.append(int(min(near, key=lambda s: abs(s - p))) if near else int(p))
    return n, [x0] + snapped + [x1]

def color_feats(S, m):
    f = {}
    px = S[m].astype(np.float32)               # N x 3 RGB
    gray = px.mean(1); f["gray_mean"] = float(gray.mean()); f["gray_p1"] = q(gray, 1); f["gray_p99"] = q(gray, 99)
    f["contrast_rel"] = (f["gray_p99"] - f["gray_p1"]) / (f["gray_mean"] + 1)
    for i, c in enumerate("rgb"):
        f[f"{c}_mean"] = float(px[:, i].mean()); f[f"{c}_p99"] = q(px[:, i], 99); f[f"{c}_p1"] = q(px[:, i], 1)
    hsv = cv2.cvtColor(S, cv2.COLOR_RGB2HSV_FULL)[m].astype(np.float32)
    sat = hsv[:, 1] / 255; hue = hsv[:, 0] * 360 / 256
    f["sat_mean"] = float(sat.mean()); f["sat_p90"] = q(sat, 90); f["sat_p99"] = q(sat, 99)
    rg = px[:, 0] - px[:, 1]; yb = 0.5 * (px[:, 0] + px[:, 1]) - px[:, 2]
    f["colorfulness"] = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    strong = sat > 0.35
    f["frac_magenta"] = float(np.mean(strong & (hue > 270) & (hue < 340)))
    f["frac_green"] = float(np.mean(strong & (hue > 80) & (hue < 160)))
    f["frac_cyan"] = float(np.mean(strong & (hue > 160) & (hue < 220)))
    f["frac_saturated_px"] = float(np.mean(px.max(1) >= 250))
    f["frac_bright"] = float(np.mean(gray > 200)); f["frac_dark"] = float(np.mean(gray < 40))
    h, _ = np.histogram(hue[sat > 0.1], bins=36, range=(0, 360)); p = h / max(h.sum(), 1)
    f["hue_entropy"] = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return f

def profile_band(p, lo, hi):
    """band-pass a 1-D profile: keep periods ~[lo, hi] samples."""
    if len(p) < 3 * hi: hi = max(lo + 2, len(p) // 3)
    return uniform_filter1d(p, lo, mode="nearest") - uniform_filter1d(p, hi, mode="nearest")

def lowres_feats(S, m, bounds):
    """S: rotated RGB at 1/8 res (uint8), m: eroded valid mask."""
    f = {}
    Sf = S.astype(np.float32); gray = Sf.mean(2); tot = Sf.sum(2) + 1e-3
    chroma = [Sf[..., 0] / tot, Sf[..., 1] / tot, Sf[..., 2] / tot]
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F)); f["texture"] = float(np.median(lap[m]))
    flat_lin, flat_quad, flat_chroma, band_row, band_col, band_rel, band_gray, xprof_ratio, colband, colband_rel = [], [], [], [], [], [], [], [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        a, b = int(a) + 3, int(b) - 3
        if b - a < 40: continue
        rows = m[:, a:b].all(1)
        if rows.sum() < 100: continue
        sub = gray[rows, a:b]
        # ---- flattening: across-track intensity trend within this NCCM
        cp = sub.mean(0); x = np.linspace(-1, 1, len(cp))
        c2, c1, c0 = np.polyfit(x, cp, 2)
        flat_lin.append(abs(c1) / (cp.mean() + 1)); flat_quad.append(abs(c2) / (cp.mean() + 1))
        cps = uniform_filter1d(cp, max(3, len(cp) // 20))
        rp = sub.mean(1); rps = uniform_filter1d(rp, max(3, len(cp) // 20))
        # compare across-track variation with along-track variation over an equal length
        L = len(cps); seg = rps[: (len(rps) // L) * L].reshape(-1, L) if len(rps) >= L else rps[None]
        along = np.median(seg.max(1) - seg.min(1))
        xprof_ratio.append((cps.max() - cps.min()) / (along + 1))
        fc = []
        for ch in chroma:
            cpc = ch[rows, a:b].mean(0); fc.append(abs(np.polyfit(x, cpc, 1)[0]))
        flat_chroma.append(max(fc))
        # ---- across-track colour banding: chroma varies along-track in bands
        br, bc = [], []
        for ch in chroma:
            rp_c = ch[rows, a:b].mean(1); cp_c = ch[rows, a:b].mean(0)
            br.append(np.std(profile_band(rp_c, 3, 60))); bc.append(np.std(profile_band(cp_c, 3, 60)))
        band_row.append(max(br)); band_col.append(max(bc)); band_rel.append(max(br) / (max(bc) + 1e-5))
        band_gray.append(np.std(profile_band(rp / (rp.mean() + 1), 3, 60)))
        # column (across-track) mid-frequency brightness bands, e.g. vertical streaks over water
        cb = np.std(profile_band(cp / (cp.mean() + 1), 3, 60)); colband.append(cb)
        colband_rel.append(cb / (band_gray[-1] + 1e-4))
    f["flat_lin_max"] = q(flat_lin, 100); f["flat_lin_mean"] = q(flat_lin, 50)
    f["flat_quad_max"] = q(flat_quad, 100); f["flat_chroma_max"] = q(flat_chroma, 100)
    f["flat_xprof_ratio_max"] = q(xprof_ratio, 100); f["flat_xprof_ratio_med"] = q(xprof_ratio, 50)
    f["band_row_max"] = q(band_row, 100); f["band_row_med"] = q(band_row, 50)
    f["band_col_med"] = q(band_col, 50); f["band_rel_max"] = q(band_rel, 100); f["band_rel_med"] = q(band_rel, 50)
    f["band_gray_med"] = q(band_gray, 50)
    f["colband_gray_max"] = q(colband, 100); f["colband_gray_med"] = q(colband, 50); f["colband_rel_max"] = q(colband_rel, 100)
    # ---- whole-swath across-track profile (flattening across the full width)
    sl = slice(int(bounds[0]) + 3, int(bounds[-1]) - 3)
    rows = m[:, sl].mean(1) > 0.97
    if rows.sum() > 100:
        gg = np.where(m[rows, sl], gray[rows, sl], np.nan); cp = np.nanmean(gg, 0)
        cp = np.where(np.isfinite(cp), cp, np.nanmean(cp))
        cps = uniform_filter1d(cp, max(3, len(cp) // 40)); f["swath_xprof_range"] = float((cps.max() - cps.min()) / (cp.mean() + 1))
    else: f["swath_xprof_range"] = np.nan
    # ---- FPA norm: colour / brightness step across each NCCM seam vs. control positions mid-NCCM
    def step(xs, w=12, gap=2, blk=24):
        d_c, d_g, sgn = [], [], []
        if xs - gap - w < 0 or xs + gap + w >= S.shape[1]: return np.nan, np.nan, np.nan
        L = slice(xs - gap - w, xs - gap); R = slice(xs + gap, xs + gap + w)
        ok = m[:, L].all(1) & m[:, R].all(1)
        idx = np.where(ok)[0]
        if len(idx) < 3 * blk: return np.nan, np.nan, np.nan
        for r0 in range(0, len(idx) - blk, blk):
            rr = idx[r0:r0 + blk]
            dc = max(abs(ch[rr, L].mean() - ch[rr, R].mean()) for ch in chroma)
            dg = (gray[rr, L].mean() - gray[rr, R].mean()) / (gray[rr, L].mean() + gray[rr, R].mean() + 1) * 2
            d_c.append(dc); d_g.append(dg)
        d_g = np.array(d_g)
        return float(np.median(d_c)), float(np.median(np.abs(d_g))), float(abs(d_g.mean()) / (d_g.std() + 1e-4))
    seam_c, seam_g, seam_s, ctl_c, ctl_g = [], [], [], [], []
    for xs in bounds[1:-1]:
        c, g, s = step(int(xs)); seam_c.append(c); seam_g.append(g); seam_s.append(s)
    for a, b in zip(bounds[:-1], bounds[1:]):
        c, g, _ = step(int((a + b) / 2)); ctl_c.append(c); ctl_g.append(g)
    f["n_nccm"] = len(bounds) - 1
    f["fpa_seam_chroma_max"] = q(seam_c, 100); f["fpa_seam_gray_max"] = q(seam_g, 100); f["fpa_seam_consist_max"] = q(seam_s, 100)
    f["fpa_ctl_chroma_med"] = q(ctl_c, 50); f["fpa_ctl_gray_med"] = q(ctl_g, 50)
    f["fpa_chroma_ratio"] = f["fpa_seam_chroma_max"] / (f["fpa_ctl_chroma_med"] + 1e-4) if np.isfinite(f["fpa_seam_chroma_max"]) else np.nan
    f["fpa_gray_ratio"] = f["fpa_seam_gray_max"] / (f["fpa_ctl_gray_med"] + 1e-4) if np.isfinite(f["fpa_seam_gray_max"]) else np.nan
    # NCCM-level mean colour spread (whole strips)
    means = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        mm = m[:, int(a):int(b)]
        if mm.sum() > 1000: means.append([ch[:, int(a):int(b)][mm].mean() for ch in chroma])
    f["nccm_chroma_spread"] = float(np.ptp(np.array(means), 0).max()) if len(means) > 1 else np.nan
    return f

def persistent_feats(S, m, bounds, blk=16, okfrac=0.99, prefix=""):
    """Detector-fixed artifacts are invariant along-track; scene content is not.
    P(x): median over along-track row-blocks of the normalised across-track profile.
    Q(y): median over across-track column-blocks of the normalised along-track profile."""
    f = {}
    Sf = S.astype(np.float32); gray = Sf.mean(2); tot = Sf.sum(2) + 1e-3
    chans = {"gray": None, "cr": Sf[..., 0] / tot, "cb": Sf[..., 2] / tot}
    x0, x1 = int(bounds[0]), int(bounds[-1]); Wd = x1 - x0
    for name, ch in chans.items():
        rowsP = []
        for r0 in range(0, S.shape[0] - blk, blk):
            mm = m[r0:r0 + blk, x0:x1]; ok = mm.mean(0) > okfrac
            if ok.sum() < 0.3 * Wd: continue
            src = gray if ch is None else ch
            prof = np.where(ok, np.nanmean(np.where(mm, src[r0:r0 + blk, x0:x1], np.nan), 0), np.nan)
            ref = np.nanmedian(prof)
            rowsP.append(prof / (ref + 1e-3) - 1 if ch is None else prof - ref)
        if len(rowsP) < 5:
            for k in ("step_seam", "step_any", "step_seam_rel", "trend", "band", "consist"): f[f"P_{name}_{k}"] = np.nan
            continue
        A = np.array(rowsP); P = np.nanmedian(A, 0); cnt = np.isfinite(A).sum(0); P[cnt < 5] = np.nan
        # how consistent are row-block profiles with the median profile (persistence)
        cc = [nancorr(a - np.nanmean(a), P - np.nanmean(P)) for a in A[:: max(1, len(A) // 40)]]
        f[f"P_{name}_consist"] = q(cc, 50)
        Pf = np.where(np.isfinite(P), P, np.nanmedian(P))
        w, gap = 10, 2; stp = np.full(len(P), np.nan)
        for x in range(w + gap, len(P) - w - gap):
            stp[x] = np.nanmean(P[x + gap:x + gap + w]) - np.nanmean(P[x - gap - w:x - gap])
        a = np.abs(stp); base = np.nanmedian(a) + 1e-5
        seam_x = [int(b) - x0 for b in bounds[1:-1]]
        sv = [np.nanmax(a[max(0, sx - 6):sx + 7]) for sx in seam_x if 0 < sx < len(a)]
        f[f"P_{name}_step_seam"] = float(np.nanmax(sv)) if sv else 0.0
        f[f"P_{name}_step_seam_rel"] = f[f"P_{name}_step_seam"] / base
        f[f"P_{name}_step_any"] = float(np.nanmax(a)) / base
        # within-NCCM smooth trend (flattening): range of a heavily smoothed P inside each NCCM
        tr = []
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg = Pf[int(b0) - x0 + 4:int(b1) - x0 - 4]
            if len(seg) > 30: sm = uniform_filter1d(seg, len(seg) // 8); tr.append(sm.max() - sm.min())
        f[f"P_{name}_trend"] = q(tr, 100)
        f[f"P_{name}_band"] = float(np.std(profile_band(Pf, 3, 40)))
    # Q(y): along-track colour bands that persist across the swath (act colour banding)
    for name, ch in (("cr", chans["cr"]), ("cb", chans["cb"]), ("gray", gray)):
        cols = []
        for c0 in range(x0, x1 - 24, 24):
            mm = m[:, c0:c0 + 24]; ok = mm.mean(1) > okfrac
            if ok.sum() < 200: continue
            prof = np.where(ok, np.nanmean(np.where(mm, ch[:, c0:c0 + 24], np.nan), 1), np.nan)
            pf = np.where(np.isfinite(prof), prof, np.nanmedian(prof))
            bp = profile_band(pf, 4, 80); bp[~ok] = np.nan; cols.append(bp)
        if len(cols) < 4:
            f[f"Q_{name}_consist"] = np.nan; f[f"Q_{name}_amp"] = np.nan; continue
        A = np.array(cols); Qm = np.nanmedian(A, 0)
        f[f"Q_{name}_consist"] = q([nancorr(A[i], A[j]) for i in range(0, len(A), 3) for j in range(i + 4, len(A), 6)], 50)
        f[f"Q_{name}_amp"] = float(np.nanstd(Qm))
    return {prefix + k: v for k, v in f.items()}

def lowtex_mask(S, m, pct=35):
    """valid pixels in smooth (low-texture) areas, e.g. water, haze, cloud tops, where flat-field errors show."""
    g = S.astype(np.float32).mean(2)
    lap = cv2.blur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (9, 9))
    thr = min(np.percentile(lap[m], pct), 6.0)
    ml = m & (lap <= thr)
    return ml, float(ml.sum() / max(m.sum(), 1))

def lowtex_feats(S, m, bounds):
    ml, frac = lowtex_mask(S, m)
    f = persistent_feats(S, ml, bounds, okfrac=0.5, prefix="L")
    f["lowtex_frac"] = frac
    return f

def extract(path, cache=None):
    import time; t0 = time.time()
    bgr = cv2.imread(path, cv2.IMREAD_COLOR); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); del bgr
    H, Wd = rgb.shape[:2]
    small = cv2.resize(rgb, (Wd // 8, H // 8), interpolation=cv2.INTER_AREA)
    m_small = valid_mask(small); ang = estimate_angle(m_small)
    # full-res rotation
    rot, _ = rotate(rgb, ang, cv2.INTER_LINEAR); del rgb
    mfull = (rot.max(2) > 8).astype(np.uint8)
    mfull = cv2.erode(mfull, np.ones((33, 33), np.uint8)) > 0
    ys, xs = np.where(mfull[::8, ::8]); y0, y1, x0, x1 = ys.min() * 8, ys.max() * 8 + 8, xs.min() * 8, xs.max() * 8 + 8
    rot = rot[y0:y1, x0:x1]; mfull = mfull[y0:y1, x0:x1]
    G = rot.mean(2, dtype=np.float32)
    f = {"angle": ang, "full_w": Wd, "full_h": H}
    f.update(striping_feats(G, mfull, "s_"))
    f.update(fft_orientation_feats(G, mfull))
    # per-channel stripe persistence (stripes may be band-specific)
    for i, c in enumerate("rgb"):
        Pc = directional_profiles(rot[..., i].astype(np.float32), mfull, axis=0)
        Pr = directional_profiles(rot[..., i].astype(np.float32), mfull, axis=1)
        f[f"s_col_corr1_{c}"] = q([nancorr(Pc[j][0], Pc[j + 1][0]) for j in range(len(Pc) - 1)], 50) if len(Pc) > 2 else np.nan
        f[f"s_row_corr1_{c}"] = q([nancorr(Pr[j][0], Pr[j + 1][0]) for j in range(len(Pr) - 1)], 50) if len(Pr) > 2 else np.nan
    del G
    # low-res rotated image for colour / gradient / seam features
    S = cv2.resize(rot, (rot.shape[1] // 8, rot.shape[0] // 8), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mfull.astype(np.uint8), (S.shape[1], S.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    del rot, mfull
    cols = np.where(ms.sum(0) > 0.2 * ms.sum(0).max())[0]; sx0, sx1 = int(cols[0]), int(cols[-1])
    sm, _ = find_seams(ms.astype(np.uint8))
    n, bounds = nccm_bounds(sx0, sx1, sm)
    if cache: np.savez_compressed(cache, S=S, ms=ms, bounds=np.array(bounds), angle=ang)
    f.update(color_feats(S, ms)); f.update(lowres_feats(S, ms, bounds)); f.update(persistent_feats(S, ms, bounds)); f.update(lowtex_feats(S, ms, bounds))
    f["swath_w_small"] = sx1 - sx0; f["seconds"] = time.time() - t0
    return f, S, ms, bounds
