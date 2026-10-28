# Integration notes

This is an overlay patch for the existing repository, not a replacement for the whole repository.

1. Back up the current `app.py`.
2. Copy this patch's `app.py`, `requirements.txt`, `README.md`, `.gitignore`, `src/`, and `tests/` into the repository root, allowing the new detection/tracking files to be added.
3. Keep the existing `models/player_detector.pt` file and any existing calibration-related files in the repository; the new active pipeline does not import or use calibration/homography code.
4. Install dependencies and run `streamlit run app.py` from the repository root.
5. Start with a short video clip and verify detections, annotated output, and exported CSV before processing the full match.

The original Streamlit page structure and major panel layout are retained. The calibration upload/status UI and simulated/random metrics were removed because the project explicitly uses no homography/calibration and must not show fabricated analytics.


## Analytics update
- Added team comparison, top track, detection activity, and image-relative distribution charts before the data preview/export section.
- Added independent team, player ID, time-window, and confidence slicers for player-specific analysis.
- Team labels now use a central torso crop, saturated-pixel filtering, LAB color distance, an ambiguity fallback to Unknown, and per-track majority smoothing. This is still a heuristic, not a trained jersey/team classifier; adjust the sidebar jersey reference colors to match the actual shirts.
- Image movement now drops extreme single-sample jumps (>18% of frame diagonal) to reduce obvious tracking-ID-switch inflation. It remains pixel-space movement and must not be interpreted as metres or speed.
- Plotly charts are used when available; a Streamlit chart fallback is provided.


## V3 tracking reliability changes
- Adds `src/tracking/bytetrack_custom.yaml` with a longer track buffer for short occlusions in sampled broadcast footage. This is a tuning attempt, not a guarantee of better identity accuracy.
- Uses a less aggressive IoU NMS setting (`0.45`) to avoid suppressing overlapping player boxes too readily; validate duplicate boxes on the same clip.
- Player track summaries now include observed duration, median image-space speed (px/s), and 90th-percentile image-space speed. Motion steps across gaps >1 second or jumps >8% of frame diagonal are excluded.
- Do not interpret px/s as metres/s. Real-world speed requires camera calibration/homography, which this project intentionally does not use.
- Compare current and previous runs on the same manually reviewed clip before claiming accuracy improvement.
