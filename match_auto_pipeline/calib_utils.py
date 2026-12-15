"""Calibration helpers: camera-motion compensation + pitch overlay for visual checking."""
import cv2
import numpy as np

from config import *


def to_pitch(H, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


class CameraMotion:
    """Chains frame-to-frame global motion so ANY frame can be mapped back to frame 0.
    G_t maps pixels of frame t -> pixels of frame 0. Estimated from background features (players masked out,
    scoreboard/logo borders ignored). A failed estimate keeps the previous motion (counted in .fallbacks)."""

    def __init__(self, scale=CAM_SCALE):
        self.s, self.prev, self.prev_mask = scale, None, None
        self.G, self.fallbacks, self.steps = np.eye(3), 0, 0

    def _mask(self, shape, boxes):
        h, w = shape
        m = np.zeros((h, w), np.uint8)
        my, mx = int(CAM_MARGIN_Y * h), int(CAM_MARGIN_X * w)
        m[my:h - my, mx:w - mx] = 255
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(m, (int(x1 * self.s) - 6, int(y1 * self.s) - 6), (int(x2 * self.s) + 6, int(y2 * self.s) + 6), 0, -1)
        return m

    @staticmethod
    def _step(a, b, mask):
        p0 = cv2.goodFeaturesToTrack(a, 500, 0.01, 8, mask=mask)
        if p0 is None or len(p0) < 20:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 20:
            return None
        S, inl = cv2.findHomography(p1[ok], p0[ok], cv2.RANSAC, 2.0)        # current -> previous
        if S is None or inl.sum() < 15:
            return None
        S = S / S[2, 2]
        if abs(S[2, 0]) > 2e-3 or abs(S[2, 1]) > 2e-3:
            return None
        if not 0.9 < np.sqrt(abs(np.linalg.det(S[:2, :2]))) < 1.1:
            return None
        return S

    def update(self, frame, boxes):
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = self._mask(gray.shape, boxes)
        if self.prev is not None:
            self.steps += 1
            S = self._step(self.prev, gray, self.prev_mask)
            if S is None:
                self.fallbacks += 1
            else:
                D = np.diag([self.s, self.s, 1.0])
                self.G = self.G @ (np.linalg.inv(D) @ S @ D)
        self.prev, self.prev_mask = gray, mask
        return self.G.copy()


def motion_summary(G, w, h):
    """How far did the camera move? (image of the frame centre under G_t vs frame 0, and zoom change)"""
    c = np.float32([[w / 2, h / 2]])
    shifts, zooms = [], []
    for g in G.values():
        shifts.append(np.linalg.norm(to_pitch(g, c)[0] - c[0]))
        zooms.append(np.sqrt(abs(np.linalg.det(g[:2, :2]))))
    return float(max(shifts)), float(min(zooms)), float(max(zooms))


def pitch_polylines():
    L, W = PITCH_L, PITCH_W
    t = np.linspace(0, 2 * np.pi, 48)
    circle = np.stack([L / 2 + 10 * np.cos(t), W / 2 + 10 * np.sin(t)], 1)
    return [np.float32([(0, 0), (L, 0), (L, W), (0, W), (0, 0)]), np.float32([(L / 2, 0), (L / 2, W)]), circle,
            np.float32([(0, 18), (18, 18), (18, 62), (0, 62)]), np.float32([(L, 18), (L - 18, 18), (L - 18, 62), (L, 62)]),
            np.float32([(0, 30), (6, 30), (6, 50), (0, 50)]), np.float32([(L, 30), (L - 6, 30), (L - 6, 50), (L, 50)])]


def overlay_pitch(frame, H, color=(0, 255, 0)):
    """Draw the pitch lines on a video frame through the inverse of H (pixel -> pitch). Returns a copy."""
    out, Hi = frame.copy(), np.linalg.inv(H)
    for line in pitch_polylines():
        dense = np.concatenate([np.linspace(a, b, 25) for a, b in zip(line[:-1], line[1:])])
        p = to_pitch(Hi, dense)
        ok = np.isfinite(p).all(1) & (np.abs(p) < 20000).all(1)
        for i in range(len(p) - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(out, tuple(p[i].astype(int)), tuple(p[i + 1].astype(int)), color, 3)
    return out
