"""Step 4: dashboard VIDEO  ->  outputs/dashboard_video.mp4   (like final_video.mp4)
 top-left : the broadcast clip with tracked boxes (team colours, referee yellow, ball orange)
 top-right: 2D pitch with every player, each team's shape (convex hull) and its size in metres
 bottom   : running heatmaps ("so far") for both teams + match info panel
Needs data/tracks.csv from step 1 (with the pixel boxes) and the original video. Quick test:  python step4_dashboard_video.py --frames 150
"""
import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import viz
from config import *

W, H, BG = 1920, 1080, (18, 18, 18)
BROAD = (10, 10, 1060, 596)          # x, y, w, h of each panel
PITCH = (1080, 10, 830, 553)
HEAT = [(10, 620, 640, 427), (660, 620, 640, 427)]
INFO = (1320, 620, 590, 427)
REF_BGR, BALL_BGR = (0, 255, 255), (0, 165, 255)


def team_bgr():
    """Team colour for drawing = the picked shirt colour (kits.json), brightened if very dark."""
    picks = None
    if KITS_JSON.exists():
        k = json.loads(KITS_JSON.read_text(encoding="utf-8"))
        picks = k["samples"] if k.get("teams") == TEAM_NAMES else None
    default = [(40, 40, 230), (245, 245, 245)]
    out = {}
    for i, t in enumerate(TEAM_NAMES):
        v = [s["bgr"] for s in picks if s["team"] == t and s["role"] == "outfield"] if picks else []
        c = np.median(v, axis=0) if v else np.array(kit_bgr(KIT_COLORS[t]) if t in KIT_COLORS else default[i], float)
        lum = 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]
        if lum < 90:                                           # dark kit (navy): brighten but keep its hue
            c = np.clip(c * (125 / max(lum, 20)), 0, 255)
        out[t] = tuple(int(v) for v in c)
    return out


def to_h264(src, dst):
    """mp4v is not playable in browsers; re-encode to H.264 when imageio-ffmpeg is installed."""
    try:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-preset", "veryfast", "-movflags", "+faststart", str(dst)], check=True, capture_output=True)
        return True
    except Exception:
        return False


def load_names():
    """track_id -> (jersey number, short name) from data/track_map.csv + lineups.csv (empty if nobody is identified yet)."""
    if not TRACK_MAP.exists():
        return {}
    info = load_lineups().set_index("player_id")
    names = {}
    for tid, pid in pd.read_csv(TRACK_MAP)[["track_id", "player_id"]].itertuples(index=False):
        if pid in info.index:
            full = viz.ascii_name(info.at[pid, "player_name"]).strip()
            names[int(tid)] = (int(info.at[pid, "jersey_number"]), full if len(full) <= 12 else full.split()[-1])
    return names


def label_box(img, x1, y1, color, label):
    """Small filled tag above a box: dark text on a light team colour, white text on a dark one."""
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    y0 = max(y1 - th - 10, 0)
    cv2.rectangle(img, (x1, y0), (x1 + tw + 10, y0 + th + 10), color, -1)
    dark = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2] < 120
    cv2.putText(img, label, (x1 + 5, y0 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255) if dark else (0, 0, 0), 1, cv2.LINE_AA)


def put(canvas, img, box):
    x, y, w, h = box
    canvas[y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def text(img, s, org, scale=0.8, color=(255, 255, 255), th=2):
    cv2.putText(img, viz.ascii_name(s), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def main():
    tr = pd.read_csv(TRACKS).merge(load_teams(), on="track_id", how="left")
    tr["team"] = tr.team.fillna("other")
    has_boxes = {"bx1", "by1", "bx2", "by2"} <= set(tr.columns)
    max_frames = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else None
    n = int(tr.frame.max()) + 1
    if max_frames:
        n = min(n, max_frames)
    colors = team_bgr()
    names = load_names()
    TID = tr.track_id.values
    idx = tr.groupby("frame").indices
    ent, team = tr.entity_type.values, tr.team.values
    X, Y = tr.x.values, tr.y.values
    B = tr[["bx1", "by1", "bx2", "by2"]].values if has_boxes else None

    cap = cv2.VideoCapture(str(VIDEO)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    raw_path, final_path = OUT / "dashboard_raw.mp4", OUT / "dashboard_video.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    pitch_base, P = viz.pitch_template(PITCH[2], PITCH[3], pad=0.03)
    counts = {t: np.zeros((int(PITCH_W), int(PITCH_L)), np.float32) for t in TEAM_NAMES}
    heat_img = {}

    for f in tqdm(range(n), unit="frame"):
        ok, frame = cap.read()
        if not ok:
            break
        canvas = np.full((H, W, 3), BG, np.uint8)
        rows = idx.get(f, np.array([], int))

        # --- broadcast panel with boxes ---
        bx, by, bw, bh = BROAD
        s = min(bw / frame.shape[1], bh / frame.shape[0])
        view = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ox, oy = bx + (bw - view.shape[1]) // 2, by + (bh - view.shape[0]) // 2
        pitch = pitch_base.copy()
        pts = {t: [] for t in TEAM_NAMES}
        for r in rows:
            e, t = ent[r], team[r]
            if e == "ball":
                col = BALL_BGR
            elif t in colors:
                col = colors[t]
            elif e in PLAYER_TYPES:
                col = REF_BGR                                     # person that belongs to neither team = referee
            else:
                continue
            if B is not None:
                x1, y1, x2, y2 = (B[r] * s).astype(int)
                if e == "ball":
                    cv2.circle(view, ((x1 + x2) // 2, (y1 + y2) // 2), 9, col, 2, cv2.LINE_AA)
                else:
                    cv2.rectangle(view, (x1, y1), (x2, y2), col, 2)
                    if TID[r] in names:
                        lab = f"{names[TID[r]][0]} {names[TID[r]][1]}"
                    else:
                        lab = "GK" if e == "goalkeeper" else ("Player" if t in colors else "Ref")
                    label_box(view, x1, y1, col, lab)
            px, py = P(X[r], Y[r])
            if e == "ball":
                cv2.drawMarker(pitch, (px, py), (255, 255, 255), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)
            else:
                rad = 10 if TID[r] in names else 7
                cv2.circle(pitch, (px, py), rad, col, -1, cv2.LINE_AA)
                cv2.circle(pitch, (px, py), rad, (255, 255, 255) if col != (255, 255, 255) else (90, 90, 90), 1, cv2.LINE_AA)
                if t in pts:
                    pts[t].append((X[r], Y[r]))
                    counts[t][min(int(Y[r]), int(PITCH_W) - 1), min(int(X[r]), int(PITCH_L) - 1)] += 1
        canvas[oy:oy + view.shape[0], ox:ox + view.shape[1]] = view

        # --- pitch panel: team shape (hull) + size in metres ---
        sizes = {}
        overlay = pitch.copy()
        for t, p in pts.items():
            if len(p) >= 3:
                hull = cv2.convexHull(np.array([P(x, y) for x, y in p], np.int32))
                cv2.fillPoly(overlay, [hull], colors[t])
            if len(p) >= 2:
                a = np.array(p)
                sizes[t] = ((a[:, 0].max() - a[:, 0].min()) * 105 / PITCH_L, (a[:, 1].max() - a[:, 1].min()) * 68 / PITCH_W)
        pitch = cv2.addWeighted(overlay, 0.28, pitch, 0.72, 0)
        for r in rows:                                             # redraw dots above the hulls
            if ent[r] != "ball" and team[r] in colors:
                px, py = P(X[r], Y[r]); rad = 10 if TID[r] in names else 7
                cv2.circle(pitch, (px, py), rad, colors[team[r]], -1, cv2.LINE_AA)
                if TID[r] in names:                                 # jersey number inside the dot
                    c = colors[team[r]]; dark = 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2] < 120
                    num = str(names[TID[r]][0]); (tw, th), _ = cv2.getTextSize(num, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                    cv2.putText(pitch, num, (px - tw // 2, py + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255) if dark else (0, 0, 0), 1, cv2.LINE_AA)
        put(canvas, pitch, PITCH)
        yy = PITCH[1] + PITCH[3] + 8
        cv2.rectangle(canvas, (PITCH[0], yy), (PITCH[0] + PITCH[2], yy + 34), (30, 30, 30), -1)
        for i, t in enumerate(TEAM_NAMES):
            xx = PITCH[0] + 20 + i * (PITCH[2] // 2)
            cv2.circle(canvas, (xx, yy + 17), 8, colors[t], -1, cv2.LINE_AA)
            sz = f"{sizes[t][0]:.0f} x {sizes[t][1]:.0f} m" if t in sizes else "-"
            text(canvas, f"{t}  {sz}", (xx + 16, yy + 25), 0.62)

        # --- running heatmaps ---
        if f % 4 == 0 or not heat_img:
            for t in TEAM_NAMES:
                heat_img[t] = viz.heat_panel(counts[t], *HEAT[0][2:], title=f"{t} - where its players were (so far)", sigma=2.4)
        for t, box in zip(TEAM_NAMES, HEAT):
            put(canvas, heat_img[t], box)

        # --- info panel ---
        ix, iy, _, _ = INFO
        text(canvas, f"{TEAM_NAMES[0]} vs {TEAM_NAMES[1]}", (ix + 10, iy + 55), 1.5, th=3)
        text(canvas, f"frame {f + 1} / {n}", (ix + 10, iy + 110), 0.85, (170, 170, 170), 1)
        sec = int(f / fps)
        text(canvas, f"{sec // 60:02d}:{sec % 60:02d}", (ix + 10, iy + 170), 1.7, (110, 230, 110), 3)
        for i, (lab, col) in enumerate([(TEAM_NAMES[0], colors[TEAM_NAMES[0]]), (TEAM_NAMES[1], colors[TEAM_NAMES[1]]),
                                        ("Referee", REF_BGR), ("Ball", BALL_BGR)]):
            cv2.circle(canvas, (ix + 22, iy + 235 + i * 42), 10, col, -1, cv2.LINE_AA)
            text(canvas, lab, (ix + 48, iy + 244 + i * 42), 0.85)
        writer.write(canvas)
    writer.release(); cap.release()

    if to_h264(raw_path, final_path):
        raw_path.unlink()
        print(f"saved {final_path} (H.264, plays in the browser)")
    else:
        raw_path.replace(final_path)
        print(f"saved {final_path} (mp4v - install 'imageio-ffmpeg' so the app can play it in the browser)")


if __name__ == "__main__":
    main()
