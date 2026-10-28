import pandas as pd
from src.tracking.tracker import summarize_tracking


def test_empty_summary_is_zeroed():
    result = summarize_tracking(pd.DataFrame())
    assert result["unique_tracks"] == 0
    assert result["detections"] == 0


def test_summary_uses_actual_rows():
    df = pd.DataFrame([
        {"track_id": 7, "class_name": "player", "team": "Team 1", "center_x": 10, "center_y": 10, "frame_index": 0, "timestamp_sec": 0.0, "frame_width": 100, "frame_height": 100, "confidence": 0.9},
        {"track_id": 7, "class_name": "player", "team": "Team 1", "center_x": 13, "center_y": 14, "frame_index": 2, "timestamp_sec": 0.08, "frame_width": 100, "frame_height": 100, "confidence": 0.9},
        {"track_id": 3, "class_name": "referee", "team": "Referee", "center_x": 20, "center_y": 10, "frame_index": 0, "timestamp_sec": 0.0, "frame_width": 100, "frame_height": 100, "confidence": 0.8},
    ])
    result = summarize_tracking(df)
    assert result["unique_tracks"] == 1
    assert result["detections"] == 3
    assert result["team1_detections"] == 2
    assert result["referee_detections"] == 1
    assert result["image_movement_px"] == 5.0
