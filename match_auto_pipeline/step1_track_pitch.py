"""Step 1: video -> data/tracks.csv (+ track_teams.csv, track_colors.csv, track_thumbs.npz, calibration QA image)

Uses YOUR detector (classes: ball / goalkeeper / player / referee) when its weights are found, otherwise a generic COCO model.
Pitch mapping = clicked calibration (step0) + automatic CAMERA-MOTION compensation, so a panning / zooming broadcast
camera keeps players on the right part of the pitch.
tracks.csv: frame, period, time_sec, entity_type (player|goalkeeper|referee|ball), track_id, x, y (pitch units, 120 x 80),
            bx1, by1, bx2, by2 (pixel box in the video, used by step4_dashboard_video.py)
Quick test on the first N frames:  python step1_track_pitch.py --frames 150
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO

from calib_utils import CameraMotion, motion_summary, overlay_pitch, to_pitch
from config import *
from team_assign import assign_teams, save_team_check, safe_save


def torso_color(frame, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = y2 - y1, x2 - x1
    crop = frame[max(y1 + int(.2 * h), 0):y1 + int(.5 * h), max(x1 + int(.25 * w), 0):x1 + int(.75 * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    keep = ~((hsv[:, 0] > 35) & (hsv[:, 0] < 85) & (hsv[:, 1] > 60))      # drop grass pixels
    px = crop.reshape(-1, 3)[keep]
    return px.mean(0) if len(px) > 10 else None


def role_map(model):
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    if {"ball", "player"} <= set(names.values()):
        roles = {i: n for i, n in names.items() if n in ("ball", "goalkeeper", "player", "referee")}
        print(f"detector classes: {roles}")
        return roles
    print("generic COCO detector: person -> player, sports ball -> ball (no goalkeeper / referee classes)")
    return {0: "player", 32: "ball"}


def main():
    if len(PIXEL_PTS) < 4:
        sys.exit("No calibration found. Run:  python step0_calibrate.py   first.")
    max_frames = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else None
    Hcal, _ = cv2.findHomography(np.float32(PIXEL_PTS), np.float32(PITCH_PTS))
    cap = cv2.VideoCapture(str(VIDEO)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    if max_frames:
        n_frames = min(n_frames, max_frames)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"device: {'GPU' if device == 0 else 'CPU (slow!)'} | frames: {n_frames} | fps: {fps:.1f} | weights: {YOLO_WEIGHTS}", flush=True)

    tracker, ball_model = YOLO(YOLO_WEIGHTS), YOLO(YOLO_WEIGHTS)   # separate: predict() would reset tracker state
    roles = role_map(tracker)
    people_ids = [i for i, r in roles.items() if r != "ball"]
    ball_ids = [i for i, r in roles.items() if r == "ball"]
    cam = CameraMotion() if CAM_COMPENSATE else None

    raw, G, colors, thumbs, last_thumb, snaps = [], {}, {}, {}, {}, {}
    snap_at = {0, n_frames // 2, n_frames - 1}
    stream = tracker.track(source=str(VIDEO), tracker="bytetrack.yaml", classes=people_ids, conf=PLAYER_CONF, iou=TRACK_IOU,
                           imgsz=1280, device=device, stream=True, persist=True, verbose=False)
    for f, r in enumerate(tqdm(stream, total=n_frames, unit="frame")):
        if max_frames and f >= max_frames:
            break
        frame, boxes = r.orig_img, []
        if r.boxes is not None and len(r.boxes) and r.boxes.id is not None:
            xyxy = r.boxes.xyxy.cpu().numpy(); cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy(); ids = r.boxes.id.cpu().numpy().astype(int)
            for box, c, cf, tid in zip(xyxy, cls, conf, ids):
                role = roles.get(int(c))
                if role is None:
                    continue
                boxes.append(box)
                raw.append((f, role, int(tid), float(cf), float((box[0] + box[2]) / 2), float(box[3]), *[float(v) for v in box]))   # foot point + box
                col = torso_color(frame, box)
                if role == "player" and col is not None:
                    colors.setdefault(int(tid), []).append(col)
                if len(thumbs.setdefault(int(tid), [])) < 1 or (len(thumbs[tid]) < 3 and f - last_thumb.get(int(tid), -999) >= 40):
                    x1, y1, x2, y2 = (int(v) for v in box)
                    th = frame[max(y1, 0):y2, max(x1, 0):x2]
                    if th.size:
                        thumbs[int(tid)].append(cv2.resize(th, (36, 72))); last_thumb[int(tid)] = f
        G[f] = cam.update(frame, boxes) if cam else np.eye(3)

        b = ball_model.predict(frame, classes=ball_ids, conf=BALL_CONF, imgsz=BALL_IMGSZ, device=device, verbose=False)[0]
        if len(b.boxes):
            i = int(b.boxes.conf.cpu().numpy().argmax())
            x1, y1, x2, y2 = b.boxes.xyxy[i].cpu().numpy()
            raw.append((f, "ball", -1, float(b.boxes.conf[i]), float((x1 + x2) / 2), float((y1 + y2) / 2), float(x1), float(y1), float(x2), float(y2)))
        if f in snap_at:
            snaps[f] = frame.copy()

    # ---- pixel -> pitch for every detection: H_t = H_calibration @ inv(G_ref) @ G_t ----
    ref = min(CALIB_FRAME, max(G))
    A = Hcal @ np.linalg.inv(G[ref])
    df = pd.DataFrame(raw, columns=["frame", "entity_type", "track_id", "conf", "px", "py", "bx1", "by1", "bx2", "by2"])
    xy = np.zeros((len(df), 2))
    pix = df[["px", "py"]].values
    for f, idx in df.groupby("frame").indices.items():
        xy[idx] = to_pitch(A @ G[f], pix[idx])
    df["x"], df["y"] = xy[:, 0], xy[:, 1]

    # ---- calibration QA ----
    h, w = next(iter(snaps.values())).shape[:2]
    ppl = df[df.entity_type.isin(PLAYER_TYPES)]
    inside = float(((ppl.x.between(-2, PITCH_L + 2)) & (ppl.y.between(-2, PITCH_W + 2))).mean()) if len(ppl) else 0.0
    shift, zmin, zmax = motion_summary(G, w, h)
    print(f"\nCALIBRATION QA  | player foot points on the pitch: {inside:.0%} (want > 90%)")
    print(f"                | camera moved up to {shift:.0f}px ({shift / w:.0%} of frame width), zoom {zmin:.2f}-{zmax:.2f}, "
          f"motion estimate failed on {cam.fallbacks if cam else 0}/{cam.steps if cam else 0} frames")
    if inside < 0.8:
        print("  !! Many players land OFF the pitch -> calibration points are wrong or the camera view changes too much.")
    if cam and cam.steps and cam.fallbacks / cam.steps > 0.2:
        print("  !! Camera motion could not be tracked on >20% of frames (cuts / replays / close-ups in the clip?).")
    tiles = []
    for f in sorted(snaps):
        t = cv2.resize(overlay_pitch(snaps[f], A @ G[f]), (800, int(800 * h / w)))
        cv2.putText(t, f"frame {f}", (10, 28), 0, .8, (0, 255, 255), 2)
        tiles.append(t)
    cv2.imwrite(str(OUT / "calibration_qa.png"), np.vstack(tiles))
    print(f"                | green pitch lines on start/middle/end frames -> {OUT / 'calibration_qa.png'}  (must match the real lines)")

    # ---- save tracks (drop points far outside the pitch; clip the small remainder) ----
    keep = df.x.between(-PITCH_MARGIN, PITCH_L + PITCH_MARGIN) & df.y.between(-PITCH_MARGIN, PITCH_W + PITCH_MARGIN)
    out = df[keep].copy()
    out["x"], out["y"] = out.x.clip(0, PITCH_L).round(2), out.y.clip(0, PITCH_W).round(2)
    out["period"], out["time_sec"] = 1, (out.frame / fps).round(3)
    # one role per track (majority vote): the detector may flip a track between player / goalkeeper for a few frames
    people = out.entity_type != "ball"
    role = out[people].groupby("track_id").entity_type.agg(lambda s: s.mode().iloc[0])
    out.loc[people, "entity_type"] = out.loc[people, "track_id"].map(role)
    out[["bx1", "by1", "bx2", "by2"]] = out[["bx1", "by1", "bx2", "by2"]].round().astype(int)    # pixel box (for the dashboard video)
    out = out[["frame", "period", "time_sec", "entity_type", "track_id", "x", "y", "bx1", "by1", "bx2", "by2"]]
    safe_save(out, TRACKS)

    # ---- teams ----
    med = {t: np.median(v, axis=0) for t, v in colors.items() if len(v) >= 10}
    safe_save(pd.DataFrame([(t, *m, len(colors[t])) for t, m in med.items()], columns=["track_id", "b", "g", "r", "n"]), COLORS)
    np.savez_compressed(THUMBS, **{str(t): v[0] for t, v in thumbs.items() if v})
    team = assign_teams(med, out)
    safe_save(pd.DataFrame({"track_id": list(team), "team": list(team.values())}), TEAMS)
    save_team_check(thumbs, team)
    print(f"teams: {pd.Series(team).value_counts().to_dict()}  -> check outputs/team_check.png (fix mistakes in data/team_override.csv)")

    ball_cov = (out.entity_type == "ball").sum() / max(out.frame.nunique(), 1)
    print(f"tracks.csv: {len(out)} rows | ball detected in {ball_cov:.0%} of frames | {len(team)} tracks with a team")
    report = dict(weights=str(YOLO_WEIGHTS), frames=int(len(G)), fps=round(float(fps), 2), calibration_frame=int(ref),
                  foot_points_on_pitch=round(inside, 3), camera_shift_px=round(shift, 1), camera_zoom=[round(zmin, 3), round(zmax, 3)],
                  motion_fail_frames=int(cam.fallbacks if cam else 0), motion_steps=int(cam.steps if cam else 0),
                  ball_coverage=round(float(ball_cov), 3), tracks_with_team=len(team),
                  teams={str(k): int(v) for k, v in pd.Series(team).value_counts().items()})
    (OUT / "run_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
