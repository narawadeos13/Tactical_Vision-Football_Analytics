# Tactical AI — Football Match Analysis

A local football video-analysis workspace that turns match footage into player-tracking data, pitch-position visualisations, inferred match events, SPADL actions, player movement metrics, and exportable reports.

The project combines computer vision with pitch calibration and a Streamlit interface. The interface coordinates the workflow; the interactive calibration, kit-selection, and player-identification tools open in separate OpenCV windows on the same computer.

> **Important:** This is an analysis prototype, not an official match-statistics provider. Detection and event inference depend on video quality, camera angle, calibration, and ball visibility. Review the generated checks and outputs before drawing conclusions.

## Features

- **Player and ball detection:** YOLOv8-based detection with ByteTrack tracking.
- **Pitch calibration:** Map video-frame landmarks to a 120 × 80 pitch coordinate system.
- **Camera-motion compensation:** Estimate broadcast-camera movement so tracked positions can be mapped to pitch coordinates over time.
- **Kit-colour team assignment:** Select team, goalkeeper, and referee kit colours; review and correct team assignments.
- **Player identification:** Link tracked player IDs to the supplied lineup, using jersey-number tagging tools.
- **Event and action generation:** Infer events from tracked positions and ball movement, then build an Actions (SPADL) table.
- **Tactical visualisations:** View player positions, movement trails, team heatmaps, and event locations on a 2D pitch.
- **Movement metrics:** Estimate distance covered and top/average speed from calibrated pitch coordinates.
- **Dashboard video:** Render a video with tracking overlays, pitch visualisation, team shape, heatmaps, and match clock.
- **Exports:** Download match data, tracking data for Power BI, heatmaps, dashboard images, and rendered video.

## How the workflow works

```text
Match video + lineup CSV
          │
          ▼
   1. Pitch calibration
          │
          ▼
   2. Pick kit colours
          │
          ▼
   3. Detect and track players / ball
          │
          ▼
   4. Assign teams and identify players
          │
          ▼
   5. Build events and SPADL actions
          │
          ▼
   6. Explore analysis and export results
```

Player identification can be completed after tracking. If identities or team assignments are corrected, rebuild the events and charts so the outputs reflect those corrections.

## Repository structure

```text
.
├── app.py                         # Streamlit application and workflow controls
├── analytics.py                   # Data loading, summaries, visualisations, and exports
├── requirements.txt               # Python dependencies
├── .gitignore
└── match_auto_pipeline/
    ├── config.py                  # Pipeline paths and configuration
    ├── calib_utils.py             # Pitch mapping and camera-motion helpers
    ├── identity.py                # Player identity linking
    ├── team_assign.py             # Kit-colour team assignment
    ├── ui.py                      # Shared OpenCV interaction helpers
    ├── viz.py                     # Pitch and heatmap drawing helpers
    ├── step0_calibrate.py         # Interactive pitch calibration
    ├── step0b_pick_kits.py        # Interactive kit-colour selection
    ├── step1_track_pitch.py       # Detection, tracking, and pitch mapping
    ├── step1b_assign_teams.py     # Re-run team assignment
    ├── step2c_tag_players.py      # Tag multiple players
    ├── step2b_identify_players.py # Identify remaining tracks individually
    ├── step2_build_events_spadl.py# Build events and SPADL workbook
    ├── step3_dashboard.py         # Generate dashboard and heatmaps
    └── step4_dashboard_video.py   # Render dashboard video
```

Runtime files are generated under `match_auto_pipeline/data/` and `match_auto_pipeline/outputs/`. These folders are excluded by `.gitignore` because they contain match-specific inputs and generated results.

## Requirements

- Python 3.10 or later is recommended.
- A computer capable of running Ultralytics YOLOv8 and OpenCV.
- A local desktop session for the OpenCV interaction windows.
- A continuous football video with a sufficiently visible pitch and ball.

The dependencies are listed in [`requirements.txt`](requirements.txt): Streamlit, Ultralytics, OpenCV, NumPy, pandas, Matplotlib, scikit-learn, openpyxl, tqdm, and imageio-ffmpeg.

## Installation

Clone or download this repository, then open a terminal in the project root.

```bash
# Create a virtual environment
python -m venv .venv

# Activate it (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate it (macOS / Linux)
source .venv/bin/activate

# Install project dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run with the generic detector may download the selected YOLOv8 weights. Ensure the machine has internet access for this initial model download. Subsequent runs can use the downloaded weights locally.

## Run the application

From the repository root:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. Keep the terminal and local desktop session available while the pipeline is running: calibration, kit selection, and player tagging launch separate OpenCV windows on that computer.

## Prepare the input files

### 1. Match video

Upload a video in one of these formats:

- `.mp4`
- `.avi`
- `.mov`

For best results, use one continuous broadcast camera shot. Cuts, replays, close-ups, and major camera changes can reduce camera-motion compensation and tracking quality.

### 2. Lineup CSV

Upload a CSV containing the following columns exactly:

| Column | Description |
|---|---|
| `player_id` | Unique player identifier used to link tracks to the lineup |
| `player_name` | Player name |
| `jersey_number` | Shirt number |
| `position` | Player position |
| `team` | Team name |

The file must contain **exactly two distinct teams**. Team names are taken from this CSV. The first team listed determines the direction setting shown in the application.

Example structure (replace the sample values with your match data):

```csv
player_id,player_name,jersey_number,position,team
1,Player One,10,Forward,Team A
2,Player Two,4,Defender,Team A
3,Player Three,9,Forward,Team B
4,Player Four,5,Defender,Team B
```

Use consistent player IDs and jersey numbers. The example is illustrative only; it is not a bundled match dataset.

## Run a match: step by step

1. **Upload the match video and lineup CSV** in the sidebar.
2. **Choose the detector.** The generic YOLOv8 option is recommended. Select `yolov8m.pt`, `yolov8l.pt`, or `yolov8x.pt`; larger models are slower. You can alternatively provide a path to your own `.pt` weights.
3. **Set the attacking direction** for the first team in the lineup.
4. **Calibrate the pitch.** Open the calibration window, choose a clear frame, click at least four known pitch landmarks (six to ten well-spread landmarks are preferable), then press `q` to save. The points should cover as much of the visible pitch as possible.
5. **Pick kit colours.** Select representative shirt regions for both teams and the goalkeeper/referee roles, then press `q` to save. Include goalkeeper and referee colours to reduce incorrect team assignment.
6. **Run tracking and build events.** Optionally use a limited number of test frames first to check calibration and tracking before processing the full clip (`0` means the whole clip).
7. **Review the checks.** Inspect calibration alignment, team grouping, and the run report. Correct team assignments if needed.
8. **Identify players.** Use the all-at-once tagging window to enter jersey numbers, then use the individual fallback tool for any remaining tracks.
9. **Rebuild events and charts** after identity or team corrections.
10. **Render the dashboard video** if a video output is required.

Use **Start a new match (archive current)** before beginning a separate match when you want to move the previous match's working files into the archive. When a different uploaded video is detected, the application also archives the previous match working files.

## Explore the results

The Streamlit results area contains six sections:

- **Pitch view:** Original video, time-window selection, player positions, optional movement trails and labels, and team heatmaps.
- **Events & SPADL:** Team event summaries, event-location plots, event tables, Actions (SPADL), and lineups.
- **Players:** Player movement table and distance-covered chart.
- **Dashboard video:** Preview and download the rendered MP4, plus whole-match team heatmaps.
- **Checks:** Calibration and team-assignment quality images, kit-colour check, and run report.
- **Export:** Download match workbook, Power BI tracking CSV, heatmaps, dashboard video, and dashboard PNG when available.

## Generated files

The pipeline creates its working data under `match_auto_pipeline/data/` and results under `match_auto_pipeline/outputs/`.

| File | Purpose |
|---|---|
| `data/raw_video.mp4` | Uploaded match video saved for processing |
| `data/lineups.csv` | Supplied lineup |
| `data/calibration.json` | Saved pitch calibration points |
| `data/kits.json` | Selected kit-colour samples |
| `data/tracks.csv` | Detection and tracking records with pitch coordinates |
| `data/track_teams.csv` | Team assignment per track |
| `data/track_map.csv` | Optional mapping from track IDs to lineup player IDs |
| `outputs/match_data.xlsx` | `Events`, `Actions (SPADL)`, and `Lineups` worksheets |
| `outputs/run_report.json` | Run-level quality and processing summary |
| `outputs/team_heatmaps.png` | Team movement heatmaps |
| `outputs/match_dashboard.png` | Static match dashboard image |
| `outputs/dashboard_video.mp4` | Rendered tracking and tactical dashboard video |
| `outputs/calibration_qa.png` | Calibration quality visualisation |
| `outputs/team_check.png` | Track crops grouped by assigned team |
| `outputs/kits_check.png` | Kit-colour selection check |

Some files are created only after their corresponding pipeline step has run.

## Export and Power BI

The **Export** tab provides:

- `match_data.xlsx` — Events, Actions (SPADL), and Lineups worksheets.
- `match_tracking.csv` — tracking rows with team/player identity and pitch coordinates converted to metres (`x_m`, `y_m`).
- Team heatmaps (`.png`).
- Dashboard video (`.mp4`) and dashboard image (`.png`) when generated.

The tracking CSV can be imported into Power BI for additional analysis. Review the column meanings and filtering requirements before building measures or aggregations.

## Accuracy notes and troubleshooting

### Players appear outside the pitch

Re-run pitch calibration using a clearer frame and well-distributed landmarks. In the Checks tab, compare the calibration overlay with the real pitch lines at the beginning, middle, and end of the clip.

### Team assignment is incorrect

Recheck the selected kit colours and ensure goalkeeper/referee colours were included. Review `team_check.png`. Incorrect tracks can be corrected in `match_auto_pipeline/data/team_override.csv` using the columns `track_id,team`, then select **Re-assign teams**.

### Few or no events are detected

Event inference depends on the ball being detected and tracked through possessions. Check the ball-coverage metric and the video visibility of the ball. Low ball coverage can lead to sparse or missing events.

### Camera-motion compensation has many failed frames

Use a continuous camera shot where the pitch remains visible. Cuts, replays, close-ups, and rapid camera changes can prevent reliable motion estimation.

### Player names are missing

Run the player-tagging step. Tracks that cannot be confidently linked to a lineup player may remain unidentified; this is preferable to assigning an incorrect identity.

### OpenCV windows do not appear

Run Streamlit on a machine with a graphical desktop session. A headless server or remote deployment without display access will not show the local interactive windows as intended.

### Processing is slow or memory-intensive

Try a smaller YOLOv8 model (`yolov8m.pt`) and test a limited number of frames before running the full clip. Larger model variants generally require more compute.

## Technical stack

- **Application:** Streamlit
- **Detection:** Ultralytics YOLOv8
- **Tracking:** ByteTrack
- **Computer vision:** OpenCV
- **Data processing:** Python, pandas, NumPy
- **Visualisation:** Matplotlib and Streamlit charts
- **Machine learning utility:** scikit-learn (team assignment)
- **Exports:** Excel (`openpyxl`), CSV, PNG, MP4 (`imageio-ffmpeg`)

## Current scope and limitations

- The workflow is designed for two-team match footage and a lineup CSV with exactly two teams.
- Best results are expected from a single continuous camera view with a visible pitch and ball.
- Calibration and kit-colour selection require manual interaction.
- Player identity tagging may require manual input and review.
- Events are inferred from detections and tracking; they should be treated as estimates and validated against the source footage.
- Distance and speed are estimates derived from mapped pitch coordinates. Tracking errors, occlusion, calibration quality, and broken tracks can affect these values.
- The current application runs locally and uses local OpenCV windows; it is not configured as a headless cloud service.

## Contributing

Contributions and issue reports are welcome. When proposing changes, include:

- A concise description of the issue or improvement.
- Steps to reproduce the issue.
- Relevant console output or run-report details (remove private match data where necessary).
- The environment details, including Python and dependency versions.

Please avoid committing match footage, lineup data, generated tracking files, model weights, or other private/large assets unless you have permission and a clear reason to include them.

## License

No license file is currently included in this repository. Unless a license is added, the project should be treated as **all rights reserved**; do not assume it is open source or that reuse, redistribution, or modification is permitted.
