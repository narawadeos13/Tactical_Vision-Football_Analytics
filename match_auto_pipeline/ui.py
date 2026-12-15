"""Shared OpenCV window helper. Every interactive tool uses it, so all windows
  - fit YOUR screen the same way (frame scaled to the largest size that fits + a side panel, nothing covers the picture),
  - have large, outlined, readable text,
  - can zoom (mouse wheel or + / -, 0 = reset) and pan (right-mouse drag) to reach small things precisely."""
import sys
import unicodedata

import cv2
import numpy as np

PANEL_W = 380
MAX_UPSCALE = 2.0
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, YELLOW, GREEN, GREY, RED = (255, 255, 255), (0, 255, 255), (0, 220, 0), (150, 150, 150), (0, 0, 255)
_screen = None


def ascii_text(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()


def screen_size():
    """(width, height) of the primary screen in the same units OpenCV windows use."""
    global _screen
    if _screen:
        return _screen
    w = h = 0
    try:
        if sys.platform.startswith("win"):
            import ctypes
            user32 = ctypes.windll.user32
            w, h = int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        pass
    if w < 640 or h < 480:
        try:
            import tkinter
            root = tkinter.Tk(); root.withdraw()
            w, h = root.winfo_screenwidth(), root.winfo_screenheight(); root.destroy()
        except Exception:
            w, h = 1920, 1080
    _screen = (w, h)
    return _screen


def text(img, s, org, scale=0.6, color=WHITE, thick=1, outline=True):
    """Readable text: dark outline (on video) + colour."""
    s = ascii_text(s)
    if outline:
        cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def tag(img, x, y, label, bg, scale=0.6, avoid=None):
    """Name tag sitting on top of (x, y); kept inside the image. With `avoid` (a list of rectangles drawn so far) the tag
    moves up until it overlaps no earlier tag, so neighbouring names never hide each other."""
    label = ascii_text(label)
    (tw, th), _ = cv2.getTextSize(label, FONT, scale, 1)
    x0 = int(np.clip(x, 0, max(img.shape[1] - tw - 10, 0)))
    y0 = int(np.clip(y - th - 12, 0, max(img.shape[0] - th - 12, 0)))
    if avoid is not None:
        for _ in range(6):
            if not any(x0 < bx + bw and bx < x0 + tw + 10 and y0 < by + bh and by < y0 + th + 10 for bx, by, bw, bh in avoid):
                break
            y0 = max(y0 - (th + 12), 0) if y0 - (th + 12) >= 0 else min(y0 + (th + 12), img.shape[0] - th - 12)
        avoid.append((x0, y0, tw + 10, th + 10))
    cv2.rectangle(img, (x0, y0), (x0 + tw + 10, y0 + th + 10), bg, -1)
    dark = 0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2] < 130
    cv2.putText(img, label, (x0 + 5, y0 + th + 3), FONT, scale, WHITE if dark else (0, 0, 0), 1, cv2.LINE_AA)


def wrap(s, scale, max_w):
    """Split a string into lines that fit max_w pixels."""
    out, cur = [], ""
    for w in ascii_text(s).split(" "):
        t = (cur + " " + w).strip()
        if cur and cv2.getTextSize(t, FONT, scale, 1)[0][0] > max_w:
            out.append(cur); cur = w
        else:
            cur = t
    return out + [cur]


def put_lines(panel, items, y=30, x=12):
    """items: (text, color, scale) tuples (or plain strings, or '' for a gap). Long text wraps to the panel width.
    Returns the next free y."""
    for it in items:
        if isinstance(it, str):
            it = (it, WHITE, 0.55)
        s, color, scale = it
        for part in (wrap(s, scale, panel.shape[1] - x - 8) if s else [""]):
            if part:
                text(panel, part, (x, y), scale, color, outline=False)
            y += int(14 + 26 * scale)
        if y > panel.shape[0] - 8:
            break
    return y


def _wheel(flags):
    try:
        return cv2.getMouseWheelDelta(flags)
    except Exception:
        d = flags >> 16
        return d - 65536 if d >= 32768 else d


class Window:
    def __init__(self, name, frame_w, frame_h, panel_w=PANEL_W):
        sw, sh = screen_size()
        panel_w = int(min(panel_w, 0.22 * sw))               # narrower side panel on small screens
        k = min((sw - panel_w - 24) / frame_w, (sh - 140) / frame_h, MAX_UPSCALE)
        self.name, self.fw, self.fh, self.pw = name, int(frame_w), int(frame_h), panel_w
        self.vw, self.vh = max(320, int(frame_w * k)), max(240, int(frame_h * k))
        self.zoom, self.x0, self.y0, self.cw, self.ch = 1.0, 0, 0, self.fw, self.fh
        self.handler, self._pan = None, None          # handler(event 'down'|'move'|'up', frame_x, frame_y)
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(name, 0, 0)
        cv2.setMouseCallback(name, self._mouse)

    # ---- coordinates ----
    def to_view(self, x, y):
        return (int(round((x - self.x0) * self.vw / self.cw)), int(round((y - self.y0) * self.vh / self.ch)))

    def to_frame(self, vx, vy):
        return (self.x0 + vx * self.cw / self.vw, self.y0 + vy * self.ch / self.vh)

    @property
    def k(self):
        """screen pixels per video pixel at the current zoom"""
        return self.vw / self.cw

    # ---- zoom / pan ----
    def _clamp(self):
        self.x0 = int(np.clip(self.x0, 0, self.fw - self.cw))
        self.y0 = int(np.clip(self.y0, 0, self.fh - self.ch))

    def _zoom_at(self, vx, vy, factor):
        fx, fy = self.to_frame(vx, vy)
        z = float(np.clip(self.zoom * factor, 1.0, 10.0))
        self.zoom, self.cw, self.ch = z, int(round(self.fw / z)), int(round(self.fh / z))
        self.x0, self.y0 = int(round(fx - vx * self.cw / self.vw)), int(round(fy - vy * self.ch / self.vh))
        self._clamp()

    def zoom_key(self, key, reset=ord("0")):
        """+ / - keys and the reset key (0 by default; tools that type digits pass another key). True if handled."""
        if key in (ord("+"), ord("=")):
            self._zoom_at(self.vw / 2, self.vh / 2, 1.25)
        elif key in (ord("-"), ord("_")):
            self._zoom_at(self.vw / 2, self.vh / 2, 0.8)
        elif key == reset:
            self.zoom, self.cw, self.ch, self.x0, self.y0 = 1.0, self.fw, self.fh, 0, 0
        else:
            return False
        return True

    def _mouse(self, ev, x, y, flags, _=None):
        if ev == cv2.EVENT_MOUSEWHEEL:
            if x < self.vw:
                self._zoom_at(x, y, 1.25 if _wheel(flags) > 0 else 0.8)
            return
        if ev == cv2.EVENT_RBUTTONDOWN:
            self._pan = (x, y, self.x0, self.y0); return
        if ev == cv2.EVENT_RBUTTONUP:
            self._pan = None; return
        if ev == cv2.EVENT_MOUSEMOVE and self._pan and (flags & cv2.EVENT_FLAG_RBUTTON):
            px, py, ox, oy = self._pan
            self.x0 = int(round(ox - (x - px) * self.cw / self.vw)); self.y0 = int(round(oy - (y - py) * self.ch / self.vh))
            self._clamp(); return
        if not self.handler:
            return
        cx, cy = min(max(x, 0), self.vw - 1), min(max(y, 0), self.vh - 1)
        if ev == cv2.EVENT_LBUTTONDOWN and x < self.vw:
            self.handler("down", *self.to_frame(cx, cy))
        elif ev == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
            self.handler("move", *self.to_frame(cx, cy))
        elif ev == cv2.EVENT_LBUTTONUP:
            self.handler("up", *self.to_frame(cx, cy))

    # ---- drawing ----
    def render(self, frame):
        """The visible part of the frame, scaled to the viewport (a fresh image you can draw on)."""
        crop = frame[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw]
        if crop.size == 0:
            crop = np.zeros((self.ch, self.cw, 3), np.uint8)
        return cv2.resize(crop, (self.vw, self.vh), interpolation=cv2.INTER_AREA if self.vw < self.cw else cv2.INTER_LINEAR)

    def new_panel(self):
        return np.full((self.vh, self.pw, 3), 28, np.uint8)

    def show(self, view, panel):
        cv2.imshow(self.name, np.hstack([view, panel[:self.vh]]))

    def close(self):
        cv2.destroyWindow(self.name)
