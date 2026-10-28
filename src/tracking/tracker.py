from pathlib import Path
import json
import tempfile

import cv2
import numpy as np
import pandas as pd

from src.detection.player_detector import PlayerDetector


CSV_COLUMNS = [
    "frame_index", "timestamp_sec", "track_id", "class_id", "class_name", "confidence",
    "team", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "center_x", "center_y",
    "footpoint_x", "footpoint_y", "normalized_x", "normalized_y", "frame_width", "frame_height",
]


def _hex_to_bgr(hex_color):
    value = hex_color.lstrip("#")
    rgb = tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    return np.array([rgb[2], rgb[1], rgb[0]], dtype=np.uint8)


def _team_from_crop(frame, det, team1_hex, team2_hex):
    """Heuristic jersey classifier with explicit support for white-vs-black kits.

    Samples the central torso and uses brightness for neutral kits, LAB colour
    distance for coloured kits. Ambiguous crops remain Unknown; this is not a
    trained appearance classifier and cannot guarantee correct labels in occlusion.
    """
    name = str(det.get("class_name", "unknown")).lower()
    if name == "referee":
        return "Referee"
    if name == "ball":
        return "Ball"
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(det[k])) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    # Central upper torso: avoid head, shorts, arms and much of the background.
    left, right = max(0, x1 + int(.28*bw)), min(w, x1 + int(.72*bw))
    top, bottom = max(0, y1 + int(.20*bh)), min(h, y1 + int(.50*bh))
    crop = frame[top:bottom, left:right]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return "Unknown"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    c1_bgr, c2_bgr = _hex_to_bgr(team1_hex), _hex_to_bgr(team2_hex)
    c1_hsv = cv2.cvtColor(c1_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV).reshape(3)
    c2_hsv = cv2.cvtColor(c2_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV).reshape(3)
    # Both references are neutral (low saturation): white/black should be
    # separated by torso brightness, not rejected for lacking saturation.
    neutral_refs = int(c1_hsv[1]) < 45 and int(c2_hsv[1]) < 45
    if neutral_refs and abs(int(c1_hsv[2]) - int(c2_hsv[2])) >= 65:
        # Exclude very saturated grass/advertising pixels; retain neutral jersey
        # pixels, including dark black fabric and bright white fabric.
        mask = (sat < 115) & (val > 18) & (val < 250)
        pixels_v = val[mask]
        if pixels_v.size < max(5, int(crop.shape[0] * crop.shape[1] * .08)):
            return "Unknown"
        observed_v = float(np.median(pixels_v))
        v1, v2 = float(c1_hsv[2]), float(c2_hsv[2])
        d1, d2 = abs(observed_v-v1), abs(observed_v-v2)
        # Require a meaningful brightness margin so shadows/highlights can abstain.
        if abs(d1-d2) < 18:
            return "Unknown"
        return "Team 1" if d1 < d2 else "Team 2"

    # For coloured kits, suppress low-saturation grass/skin/background pixels.
    mask = (sat >= 30) & (val >= 30) & (val <= 250)
    pixels = crop[mask]
    if len(pixels) < max(6, int(crop.shape[0] * crop.shape[1] * .08)):
        return "Unknown"
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    observed = np.median(lab, axis=0)
    c1 = cv2.cvtColor(c1_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).astype(float).reshape(3)
    c2 = cv2.cvtColor(c2_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).astype(float).reshape(3)
    d1, d2 = float(np.linalg.norm(observed-c1)), float(np.linalg.norm(observed-c2))
    if abs(d1-d2) < 9 or min(d1, d2) > 75:
        return "Unknown"
    return "Team 1" if d1 < d2 else "Team 2"


def _draw_detection(frame, det, team1_hex, team2_hex):
    team = det["team"]
    if team == "Team 1":
        color = tuple(int(v) for v in _hex_to_bgr(team1_hex))
    elif team == "Team 2":
        color = tuple(int(v) for v in _hex_to_bgr(team2_hex))
    elif team == "Referee":
        color = (0, 165, 255)
    elif team == "Ball":
        color = (0, 255, 255)
    else:
        color = (220, 220, 220)
    x1, y1, x2, y2 = [int(round(det[k])) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    tid = det.get("track_id")
    label = f"{det['class_name']}" + (f" #{tid}" if tid is not None else "") + f" {det['confidence']:.2f}"
    cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)


def process_video(video_path, weights_path="models/player_detector.pt", frame_skip=2,
                  team1_hex="#1E40AF", team2_hex="#DC2626", device=None,
                  progress_callback=None, max_frames=None):
    """Track sampled frames, save annotated MP4 and return real detection rows + metadata.

    Coordinates are image-relative. No homography, pitch calibration, or metre conversion is used.
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video has invalid frame dimensions.")

    frame_skip = max(1, int(frame_skip))
    sample_fps = max(1.0, fps / frame_skip)
    output_dir = Path("runs/tactical")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_path.stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), sample_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create annotated MP4. Check OpenCV video codec support.")

    detector = PlayerDetector(weights_path=weights_path, device=device)
    rows = []
    frame_idx = -1
    processed = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % frame_skip != 0:
                continue
            if max_frames is not None and processed >= int(max_frames):
                break

            detections = detector.track_frame(frame, persist=True, iou=0.45)
            timestamp = frame_idx / fps
            for det in detections:
                det["team"] = _team_from_crop(frame, det, team1_hex, team2_hex)
                tid = det["track_id"]
                rows.append({
                    "frame_index": frame_idx,
                    "timestamp_sec": round(timestamp, 3),
                    "track_id": tid if tid is not None else -1,
                    "class_id": det["class_id"], "class_name": det["class_name"],
                    "confidence": round(det["confidence"], 4), "team": det["team"],
                    **{k: round(float(det[k]), 2) for k in (
                        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "center_x", "center_y",
                        "footpoint_x", "footpoint_y")},
                    "normalized_x": round(float(det["footpoint_x"]) / width, 5),
                    "normalized_y": round(float(det["footpoint_y"]) / height, 5),
                    "frame_width": width, "frame_height": height,
                })
                _draw_detection(frame, det, team1_hex, team2_hex)

            cv2.putText(frame, f"Frame {frame_idx} | image-relative tracking | sample every {frame_skip}",
                        (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            processed += 1
            if progress_callback:
                denom = max(1, (total_frames + frame_skip - 1) // frame_skip)
                progress_callback(min(1.0, processed / denom), frame_idx, total_frames)
    finally:
        cap.release()
        writer.release()

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    if not df.empty:
        # Use only real, tracked detections for track-level summaries.
        df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce").fillna(-1).astype(int)
        # Smooth team labels by per-track majority vote to reduce frame-to-frame color flicker.
        people_mask = df["class_name"].isin(["player", "goalkeeper"]) & (df["track_id"] >= 0)
        people = df.loc[people_mask]
        if not people.empty:
            valid_labels = {"Team 1", "Team 2", "Unknown"}
            for track_id, group in people.groupby("track_id"):
                labels = group.loc[group["team"].isin(valid_labels), "team"]
                if not labels.empty:
                    counts = labels.value_counts()
                    winner = counts.index[0]
                    # Require at least 60% agreement among non-unknown labels; otherwise retain Unknown.
                    if counts.iloc[0] / max(1, len(labels)) < 0.60:
                        winner = "Unknown"
                    df.loc[group.index, "team"] = winner
    metadata = {
        "input_video": video_path.name,
        "input_fps": float(fps), "sampled_fps": float(sample_fps),
        "frame_width": width, "frame_height": height,
        "total_frames": total_frames, "processed_frames": processed,
        "frame_skip": frame_skip, "duration_sec": round(total_frames / fps, 2) if total_frames else None,
        "coordinate_system": "normalized image coordinates; not calibrated pitch coordinates",
        "homography_used": False,
        "model_weights": str(weights_path),
    }
    return df, str(output_path), metadata


def _track_motion_metrics(group, max_gap_sec=1.0):
    """Robust image-space motion metrics; never imply metres or real-world speed."""
    group = group.sort_values(["timestamp_sec", "frame_index"])
    points = group[["center_x", "center_y"]].to_numpy(dtype=float)
    times = group["timestamp_sec"].to_numpy(dtype=float)
    if len(points) < 2:
        return 0.0, 0.0, 0.0
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    dt = np.diff(times)
    diagonal = float(np.hypot(group["frame_width"].iloc[0], group["frame_height"].iloc[0])) if {"frame_width", "frame_height"}.issubset(group.columns) else float("inf")
    # Reject long gaps and implausible jumps, which are common signatures of ID switches.
    valid = (dt > 0) & (dt <= max_gap_sec) & (distances <= 0.08 * diagonal)
    if not np.any(valid):
        return 0.0, 0.0, 0.0
    speeds = distances[valid] / dt[valid]
    # Median is less sensitive than mean to residual noisy detections.
    return float(distances[valid].sum()), float(np.median(speeds)), float(np.percentile(speeds, 90))


def summarize_tracking(df):
    """Calculate only summaries supported by detection/tracking rows."""
    if df is None or df.empty:
        return {
            "unique_tracks": 0, "detections": 0, "players_seen": 0,
            "team1_detections": 0, "team2_detections": 0,
            "referee_detections": 0, "ball_detections": 0,
            "image_movement_px": 0.0, "median_image_speed_px_sec": 0.0,
        }
    tracked = df[df["track_id"] >= 0]
    player_rows = df[df["class_name"].isin(["player", "goalkeeper"]) & (df["track_id"] >= 0)]
    unique_tracks = int(player_rows["track_id"].nunique())
    movement, speeds = 0.0, []
    for _, group in player_rows.groupby("track_id"):
        dist, med_speed, _ = _track_motion_metrics(group)
        movement += dist
        if med_speed > 0:
            speeds.append(med_speed)
    return {
        "unique_tracks": unique_tracks,
        "detections": int(len(df)),
        "players_seen": unique_tracks,
        "team1_detections": int((player_rows["team"] == "Team 1").sum()),
        "team2_detections": int((player_rows["team"] == "Team 2").sum()),
        "referee_detections": int((df["class_name"] == "referee").sum()),
        "ball_detections": int((df["class_name"] == "ball").sum()),
        "image_movement_px": round(movement, 1),
        "median_image_speed_px_sec": round(float(np.median(speeds)), 2) if speeds else 0.0,
    }

def player_track_summary(df):
    """Return per-track summaries derived from sampled detections, in image-space units."""
    columns = ["track_id", "team", "class_name", "detections", "first_seen_sec", "last_seen_sec", "observed_duration_sec", "mean_confidence", "image_movement_px", "median_image_speed_px_sec", "p90_image_speed_px_sec"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)
    people = df[(df["class_name"].isin(["player", "goalkeeper"])) & (df["track_id"] >= 0)].copy()
    if people.empty:
        return pd.DataFrame(columns=columns)
    output = []
    for track_id, group in people.sort_values(["timestamp_sec", "frame_index"]).groupby("track_id"):
        group = group.sort_values("frame_index")
        movement, median_speed, p90_speed = _track_motion_metrics(group)
        first_seen = float(group["timestamp_sec"].min())
        last_seen = float(group["timestamp_sec"].max())
        output.append({
            "track_id": int(track_id),
            "team": group["team"].mode().iloc[0] if not group["team"].mode().empty else "Unknown",
            "class_name": group["class_name"].mode().iloc[0],
            "detections": int(len(group)),
            "first_seen_sec": round(first_seen, 2),
            "last_seen_sec": round(last_seen, 2),
            "observed_duration_sec": round(max(0.0, last_seen - first_seen), 2),
            "mean_confidence": round(float(group["confidence"].mean()), 3),
            "image_movement_px": round(movement, 1),
            "median_image_speed_px_sec": round(median_speed, 2),
            "p90_image_speed_px_sec": round(p90_speed, 2),
        })
    return pd.DataFrame(output, columns=columns).sort_values("detections", ascending=False).reset_index(drop=True)


def team_shape_snapshot(df):
    """Describe the most recent sampled frame using normalized screen-space spread."""
    columns = ["team", "players_in_frame", "center_x_pct", "center_y_pct", "horizontal_spread_pct", "vertical_spread_pct"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)
    people = df[df["class_name"].isin(["player", "goalkeeper"]) & (df["track_id"] >= 0)].copy()
    if people.empty:
        return pd.DataFrame(columns=columns)
    latest_frame = int(people["frame_index"].max())
    snapshot = people[people["frame_index"] == latest_frame]
    rows = []
    for team, group in snapshot.groupby("team"):
        if team not in ("Team 1", "Team 2"):
            continue
        xs = group["normalized_x"].astype(float)
        ys = group["normalized_y"].astype(float)
        rows.append({
            "team": team, "players_in_frame": int(group["track_id"].nunique()),
            "center_x_pct": round(float(xs.mean() * 100), 1),
            "center_y_pct": round(float(ys.mean() * 100), 1),
            "horizontal_spread_pct": round(float((xs.max() - xs.min()) * 100), 1) if len(xs) > 1 else 0.0,
            "vertical_spread_pct": round(float((ys.max() - ys.min()) * 100), 1) if len(ys) > 1 else 0.0,
        })
    return pd.DataFrame(rows, columns=columns)
