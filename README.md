# ⚽ Football Tactical AI

**Upload a match video. Track players, map movement to the pitch, and turn footage into tactical data.**

Tactical AI is a local football video-analysis workspace that converts match footage into player tracks, pitch positions, inferred events, player movement metrics, visual dashboards, and exportable datasets. It combines YOLOv8 detection, ByteTrack tracking, manually calibrated pitch coordinates, camera-motion compensation, kit-colour team assignment, and player identification against a lineup.

Built to explore how computer vision and football analytics can connect raw match footage with structured, usable performance data — from player positioning and team heatmaps to event tables and SPADL-format actions.

---

## Analytical and Problem-Solving Perspective

The project explores how unstructured match footage can be converted into structured information for tactical review. It connects computer vision, tracking, spatial mapping and visual analytics in one workflow.

**Capabilities demonstrated**
- Breaking a complex video-analysis problem into pipeline stages
- Integrating detection, tracking and spatial calibration components
- Converting visual observations into structured datasets
- Building dashboards and exports to support tactical review
- Identifying reliability limits and the need for validation before decisions are made

**Portfolio themes:** Applied problem-solving · Technology integration · Sports performance analytics · Data-driven decision support · Iterative development

The generated events and movement metrics are estimates. They should be checked against footage before being used for formal player or team evaluation.

---

## What it does

```
Match video + lineups.csv
          ↓
Pitch calibration (click pitch landmarks)
          ↓
Manual kit-colour selection (both teams, keepers, referee)
          ↓
YOLOv8 detection + ByteTrack tracking
          ↓
Pitch mapping + camera-motion compensation
          ↓
Team assignment + player identification
          ↓
Ball-possession segments → inferred events → SPADL-format actions
          ↓
Streamlit dashboard + CSV / Excel / PNG / MP4 exports
```

The application runs locally. The Streamlit interface controls the workflow, while calibration, kit selection, and player-tagging tools open separate OpenCV windows on the same computer.

---

## Quickstart

```bash
git clone <your-repository-url>
cd <repository-folder>
pip install -r requirements.txt
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal. Upload:

- A continuous match video (`.mp4`, `.avi`, or `.mov`).
- A lineup CSV containing both teams and their player details.

### Lineup CSV format

The CSV must contain these exact columns and exactly **two teams**:

| Column | Description |
|---|---|
| `player_id` | Unique player ID used in the lineup |
| `player_name` | Player's name |
| `jersey_number` | Shirt number |
| `position` | Player position |
| `team` | Team name; exactly two distinct team names in the file |

Example:

```csv
player_id,player_name,jersey_number,position,team
1,Player One,10,Forward,Team A
2,Player Two,7,Midfielder,Team A
3,Player Three,9,Forward,Team B
4,Player Four,4,Defender,Team B
```

Replace the example rows with the actual match lineup. Keep `player_id` unique across the two teams.

---

## Match workflow

Run the workflow from the Streamlit **Execution Hub**. The calibration, kit-selection, and identification actions open desktop windows; complete the requested interaction in those windows and return to Streamlit.

| Step | Action | What happens |
|---|---|---|
| 1 | **Calibrate pitch** | Choose a clear video frame and click at least four visible pitch landmarks to map image coordinates to pitch coordinates. |
| 2 | **Pick kit colours** | Select shirt-colour samples for both teams, goalkeepers, and the referee. |
| 3 | **Track & build events** | Run player/ball detection, tracking, pitch mapping, team assignment, event inference, and the initial dashboard generation. |
| 4 | **Tag players** | Match detected tracks to lineup players by jersey number. The all-at-once tool tags visible players in one frame; the fallback tool handles remaining tracks individually. |
| 5 | **Rebuild events & charts** | Recalculate events and dashboard outputs after player identification or manual corrections. |

Additional controls let you re-assign teams, render the dashboard video, refresh results, or archive the current match before starting another one.

### Detector options

- **Generic YOLOv8:** choose `yolov8m.pt`, `yolov8l.pt`, or `yolov8x.pt`. The selected weights are downloaded by Ultralytics when needed.
- **Custom weights:** provide the path to your own `.pt` model file.

The default detector is `yolov8m.pt`. Larger models may improve detection but require more processing time and compute resources.

---

## Dashboard

The Streamlit dashboard is organised into six views:

| View | Contents |
|---|---|
| **Pitch view** | Original match video, player positions, optional movement trails, jersey/track labels, and team heatmaps for a selected time window. |
| **Events & SPADL** | Team event summary, pass/dribble/shot visualisation, event records, SPADL-format actions, and lineups. |
| **Players** | Player/track movement table, distance covered in metres, and top-distance chart. |
| **Dashboard video** | Rendered match video with tracking overlays, a 2D pitch view, team shape, heatmaps, and match clock. |
| **Checks** | Calibration QA image, team-assignment check, selected kit colours, and the run report. |
| **Export** | Excel workbook, Power BI-ready tracking CSV, team heatmaps, dashboard video, and dashboard PNG when available. |

---

## Outputs

Generated files are stored inside `match_auto_pipeline/`:

```
match_auto_pipeline/
├── data/
│   ├── raw_video.mp4
│   ├── lineups.csv
│   ├── calibration.json
│   ├── kits.json
│   ├── tracks.csv
│   ├── track_teams.csv
│   ├── track_colors.csv
│   ├── track_thumbs.npz
│   ├── track_map.csv
│   └── team_override.csv          # optional manual team corrections
└── outputs/
    ├── match_data.xlsx
    ├── match_dashboard.png
    ├── dashboard_video.mp4
    ├── team_heatmaps.png
    ├── calibration_qa.png
    ├── team_check.png
    ├── kits_check.png
    └── run_report.json
```

Not every file exists at startup. Most are created as the corresponding workflow steps run.

### Main exports

- **`match_data.xlsx`** — contains three sheets: `Events`, `Actions (SPADL)`, and `Lineups`.
- **`match_tracking.csv`** — tracking records with team/player identity and pitch coordinates converted to metres, suitable for further analysis in Power BI or Python.
- **`team_heatmaps.png`** — team movement heatmaps.
- **`match_dashboard.png`** — static match dashboard.
- **`dashboard_video.mp4`** — rendered tracking and tactical visualisation video.

---

## Dependencies

```
streamlit
ultralytics
opencv-python
numpy
pandas
matplotlib
scikit-learn
openpyxl
tqdm
imageio-ffmpeg
```

Install all dependencies with:

```bash
pip install -r requirements.txt
```

A desktop environment is required for the OpenCV interaction windows. The first run may also need an internet connection to download the selected YOLOv8 weights. Processing speed depends on video resolution, clip length, model size, and available CPU/GPU resources.

---

## Project structure

```
tactical-ai/
├── app.py                              # Streamlit application and workflow controls
├── analytics.py                        # Result loading, pitch plots, heatmaps, player metrics, exports
├── requirements.txt
├── .gitignore
└── match_auto_pipeline/
    ├── config.py                       # Paths, pitch dimensions, detector and event settings
    ├── calib_utils.py                  # Camera-motion compensation and pitch overlays
    ├── identity.py                     # Player identity linking across broken tracks
    ├── team_assign.py                  # Kit-colour-based team assignment
    ├── ui.py                           # Shared OpenCV window helpers
    ├── viz.py                          # Pitch templates and team heatmaps
    ├── step0_calibrate.py              # Pitch landmark calibration
    ├── step0b_pick_kits.py              # Manual kit-colour selection
    ├── step1_track_pitch.py             # Detection, tracking and pitch mapping
    ├── step1b_assign_teams.py           # Re-run team assignment
    ├── step2_build_events_spadl.py      # Event inference and SPADL-format export
    ├── step2b_identify_players.py       # Individual track identification
    ├── step2c_tag_players.py             # Identify visible players together
    ├── step3_dashboard.py               # Static dashboard generation
    └── step4_dashboard_video.py         # Dashboard video rendering
```

---

## Use cases

- **Football tactical analysis** — inspect team shape, player positions, movement trails, and spatial patterns.
- **Player movement analysis** — estimate distance covered and top speed from mapped tracking coordinates.
- **Event analysis** — explore inferred passes, dribbles, shots, and interceptions with their outcomes.
- **Sports data workflows** — export structured tracking and action data for Python, Excel, or Power BI.
- **Computer vision experimentation** — work with detection, multi-object tracking, camera motion, and pitch calibration on real match footage.

---

## Known limitations

- **Best with one continuous camera view.** Cuts, replays, close-ups, and large camera changes can reduce camera-motion compensation and pitch-mapping reliability.
- **Calibration is manual.** Incorrect or poorly chosen pitch landmarks affect player coordinates, distances, heatmaps, and event locations.
- **Detection and tracking are not perfect.** Occlusion, similar kit colours, small or blurred players, and a difficult ball view can cause missed detections or fragmented tracks.
- **Team and player identity may need correction.** Review the team-check image and tag players; use `team_override.csv` for manual team corrections when needed.
- **Events are inferred from tracking.** Passes, dribbles, shots, and interceptions are heuristic estimates based on detected ball/player positions and possession segments, not manually verified event annotations.
- **Movement metrics depend on tracking quality.** Distance and speed are calculated from calibrated pitch coordinates; time outside the camera view is not counted. Implausible tracking jumps are filtered.
- **The current event pipeline is configured for one period.** Multi-period match handling and automatic direction changes are not implemented as a complete match workflow.

Treat generated metrics and events as analysis aids, and validate them against the original footage before using them for formal performance evaluation.

---

## Possible next steps

- [ ] Improve ball detection and tracking consistency.
- [ ] Add more robust automatic player re-identification across longer occlusions.
- [ ] Support multiple periods and automatic attacking-direction changes.
- [ ] Add richer event types and validation against manually annotated events.
- [ ] Improve calibration checks across camera movement and zoom changes.
- [ ] Add match-to-match comparison and player reports.

---

## License
- MIT Licence
---

## Author

**Om Narawade** — [GitHub](https://github.com/narawadeos13) · [LinkedIn](https://www.linkedin.com/in/om-narawade-0a992a248)
