"""Drawing helpers shared by step 3 (PNG), step 4 (video) and the app: pitch template + smooth team heatmaps. OpenCV only."""
import cv2
import numpy as np

PITCH_L, PITCH_W = 120.0, 80.0
GRASS = (34, 114, 34)          # BGR


def pitch_template(w, h, pad=0.04, pl=PITCH_L, pw=PITCH_W, bg=GRASS):
    """Green pitch with white markings filling a w x h panel. Returns (image, P) where P(x, y) -> pixel (int, int)."""
    img = np.full((h, w, 3), bg, np.uint8)
    mx, my = int(w * pad), int(h * pad)
    sx, sy = (w - 2 * mx) / pl, (h - 2 * my) / pw
    P = lambda x, y: (int(round(mx + x * sx)), int(round(my + y * sy)))
    th, white, aa = max(1, int(round(min(w, h) / 330))), (255, 255, 255), cv2.LINE_AA
    ell = lambda c, rx, ry, a0=0, a1=360: cv2.ellipse(img, P(*c), (int(rx * sx), int(ry * sy)), 0, a0, a1, white, th, aa)
    cv2.rectangle(img, P(0, 0), P(pl, pw), white, th, aa)
    cv2.line(img, P(pl / 2, 0), P(pl / 2, pw), white, th, aa)
    ell((pl / 2, pw / 2), 10, 10)
    cv2.circle(img, P(pl / 2, pw / 2), max(2, th), white, -1, aa)
    for x0, sgn, a0, a1 in ((0, 1, -53, 53), (pl, -1, 127, 233)):
        cv2.rectangle(img, P(x0, 18), P(x0 + sgn * 18, 62), white, th, aa)
        cv2.rectangle(img, P(x0, 30), P(x0 + sgn * 6, 50), white, th, aa)
        cv2.circle(img, P(x0 + sgn * 12, pw / 2), max(2, th), white, -1, aa)
        ell((x0 + sgn * 12, pw / 2), 10, 10, a0, a1)
    return img, P


def heat_counts(xs, ys, pl=PITCH_L, pw=PITCH_W):
    """Positions -> 1-unit grid of counts, shape (80, 120)."""
    c, _, _ = np.histogram2d(np.asarray(ys, float), np.asarray(xs, float), bins=[int(pw), int(pl)], range=[[0, pw], [0, pl]])
    return c.astype(np.float32)


def heat_panel(counts, w, h, title=None, pad=0.04, sigma=2.4, thr=0.12, alpha=0.8, pl=PITCH_L, pw=PITCH_W):
    """Smooth heatmap (blur + JET colormap, low density left transparent) drawn over the pitch."""
    img, P = pitch_template(w, h, pad, pl, pw)
    if counts is not None and counts.max() > 0:
        g = cv2.GaussianBlur(counts.astype(np.float32), (0, 0), sigma)
        g = g / max(float(g.max()), 1e-6)
        (x0, y0), (x1, y1) = P(0, 0), P(pl, pw)
        g = np.clip(cv2.resize(g, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC), 0, 1)
        color = cv2.applyColorMap((g * 255).astype(np.uint8), cv2.COLORMAP_JET).astype(np.float32)
        a = (np.clip((g - thr) / 0.06, 0, 1) * alpha)[..., None]
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1].astype(np.float32) * (1 - a) + color * a).astype(np.uint8)
    if title:
        cv2.putText(img, title, (int(w * pad), max(14, int(h * pad * 0.72))), cv2.FONT_HERSHEY_SIMPLEX, max(0.45, w / 1300), (255, 255, 255), 1, cv2.LINE_AA)
    return img


def stack_team_heatmaps(counts_by_team, w=1000, h=667, gap=18):
    """One heatmap per team, stacked vertically (like team_heatmaps.png). Returns a BGR image."""
    panels = [heat_panel(c, w, h, f"{ascii_name(t)} - where its players were") for t, c in counts_by_team.items()]
    out = np.full((len(panels) * h + (len(panels) - 1) * gap, w, 3), GRASS, np.uint8)
    for i, p in enumerate(panels):
        out[i * (h + gap): i * (h + gap) + h] = p
    return out


def ascii_name(s):
    """cv2 fonts are ASCII only: strip accents (Vinicius, Mbappe)."""
    import unicodedata
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
