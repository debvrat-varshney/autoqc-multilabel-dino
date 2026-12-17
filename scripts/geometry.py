"""Estimate along-track rotation angle and NCCM seam positions from the TCI footprint."""
import numpy as np, cv2, json
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

def load_small(path, factor=8):
    im = Image.open(path); im.draft("RGB", (im.width // factor, im.height // factor))
    return np.asarray(im.convert("RGB")), im.size

def valid_mask(rgb, thr=8):
    m = (rgb.max(2) > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1: m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return m

def estimate_angle(mask):
    """Dominant footprint-edge orientation mod 90 deg, in degrees (-45, 45]."""
    edges = cv2.Canny(mask * 255, 50, 150)
    L = int(0.08 * min(mask.shape))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1440, threshold=max(30, L // 2), minLineLength=L, maxLineGap=6)
    if lines is None: return 0.0
    l = lines[:, 0, :].astype(float)
    ang = np.degrees(np.arctan2(l[:, 3] - l[:, 1], l[:, 2] - l[:, 0]))
    a90 = (ang + 45) % 90 - 45
    w = np.hypot(l[:, 2] - l[:, 0], l[:, 3] - l[:, 1])
    hist, be = np.histogram(a90, bins=360, range=(-45, 45), weights=w)
    pk = (be[np.argmax(hist)] + be[np.argmax(hist) + 1]) / 2
    sel = np.abs(((a90 - pk + 45) % 90) - 45) < 1.0
    return float(np.average(pk + (((a90[sel] - pk + 45) % 90) - 45), weights=w[sel]))

def rotate(img, angle, interp=cv2.INTER_LINEAR):
    """Rotate so footprint edges become axis-aligned; expands canvas."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=interp, borderValue=0), M

def seams(mask_rot, min_jump_frac=0.004):
    """NCCM seams = across-track positions where the top or bottom footprint edge steps."""
    h, w = mask_rot.shape
    cols = np.where(mask_rot.sum(0) > 0.2 * mask_rot.sum(0).max())[0]
    if len(cols) < 10: return [], (0, w)
    x0, x1 = cols[0], cols[-1]
    sub = mask_rot[:, x0:x1 + 1] > 0
    top = np.argmax(sub, 0).astype(float); bot = (h - 1 - np.argmax(sub[::-1], 0)).astype(float)
    k = 5; top = cv2.medianBlur(top.astype(np.float32).reshape(1, -1), k).ravel(); bot = cv2.medianBlur(bot.astype(np.float32).reshape(1, -1), k).ravel()
    jump = min_jump_frac * h; out = []
    for prof in (top, bot):
        d = prof[6:] - prof[:-6]
        idx = np.where(np.abs(d) > jump)[0] + 3
        for i in idx:
            if 0.03 * len(prof) < i < 0.97 * len(prof): out.append(int(i + x0))
    out = sorted(out); merged = []
    for x in out:
        if merged and x - merged[-1][-1] < 0.03 * (x1 - x0): merged[-1].append(x)
        else: merged.append([x])
    return [int(np.median(m)) for m in merged], (int(x0), int(x1))
