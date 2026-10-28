# Tactical Vision — Football Analytics

This version keeps the existing Streamlit dashboard structure and replaces simulated metrics with a real video-processing pipeline.

## What works in this version

- Runs the existing YOLO detector weights without training or changing them.
- Tracks detections using Ultralytics tracking / ByteTrack.
- Uses class-specific confidence thresholds: ball `0.25`, goalkeeper `0.65`, player `0.40`, referee `0.50`.
- Keeps referees and the ball as separate classes in output rows.
- Produces an annotated MP4, detection-level CSV and JSON, and real track/detection summaries.
- Includes team jersey-colour similarity assignment based on configurable colours.
- Includes team, player ID, time range and confidence filters; heatmaps and trails are derived from actual detections.
- Supports local CPU or NVIDIA GPU inference when the installed PyTorch build supports CUDA.

## Important analytical limitations

- **No homography or pitch calibration is used.** The pitch-shaped panel maps normalized screen coordinates to a visual canvas only. Its coordinates are not real pitch coordinates.
- Movement is reported in image pixels, not metres or km. No speed is inferred.
- Possession, pressing intensity, midfield dominance, defensive-line height, or counterattacks are not claimed as measured outputs by this baseline. These require additional validated logic and/or models.
- Team assignment is a heuristic that compares the central upper-body crop with the selected jersey colours. It may fail under lighting changes, occlusion, similar kits, or incorrect colour selections.
- A referee misclassified by the detector as a player cannot be reliably identified from the class label alone.
- Track IDs may switch after occlusion or missed detections. They are tracker IDs, not verified player identities.
- Only every Nth frame is processed. Increase frame sampling density (lower frame skip) for better continuity, at the cost of runtime.

## Setup (Windows PowerShell)

Run from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA GPU inference, install a PyTorch build compatible with the computer's CUDA driver and PyTorch's published install selector. If CUDA is unavailable, select CPU or Auto in the sidebar.

Place the existing model file here:

```text
models/player_detector.pt
```

Do not commit large match videos or model weights unless you have permission to redistribute them. If needed, document how to obtain them separately.

## Run

```powershell
streamlit run app.py
```

Upload a short clip first to validate the pipeline. The annotated sampled video is written to `runs/tactical/`; CSV and JSON downloads are available in the dashboard.

## Tests

```powershell
python -m pytest tests
```
