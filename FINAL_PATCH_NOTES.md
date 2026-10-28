# Final agreed patch scope

This patch combines the white-vs-black jersey classifier update, ByteTrack tuning, team-connection visualization, and coach-oriented movement/zone analytics while preserving the existing Streamlit page structure.

## Included

1. **Team colour classification**
   - Defaults are off-white (`#F5F5F5`) and near-black (`#161616`).
   - Neutral kits are compared by brightness in a central torso crop; coloured kits use LAB colour distance.
   - Ambiguous crops return `Unknown`; labels are smoothed per track.
   - This remains a colour heuristic, not a trained re-identification model.

2. **Detection and tracking stability**
   - Keeps all four configured classes: ball, goalkeeper, player, referee.
   - Uses the custom ByteTrack config with a longer buffer for short occlusions.
   - Existing model weights are used unchanged. IDs can still switch or fragment; persistent IDs cannot be guaranteed without evaluation.

3. **Tactical board connections**
   - Adds a `Team Connections` toggle to the existing pitch panel.
   - Lines connect nearby observed positions for each team to help inspect spacing.
   - It does not claim to infer defender/midfielder/attacker roles automatically. Current positions are mapped from screen coordinates, not calibrated pitch coordinates.

4. **Coach-oriented analytics**
   - Adds image-space movement and speed estimates per track.
   - Adds left/middle/right screen-zone observation counts as a proxy for zone presence.
   - Keeps existing heatmaps, movement trails, filters, tables, and exports.
   - Does not claim metres, km/h, completed passes, possession, pressing success, or true pitch thirds. These need calibration and/or separate event detection.

## Apply

1. Back up your current project folder.
2. Extract this ZIP.
3. Copy the contents of `football_project/` over the matching files in your local project folder, keeping your existing `models/player_detector.pt`, video files, and any local data.
4. Confirm the model path is `models/player_detector.pt` (or use Custom Path in Streamlit).
5. Run from the project folder:

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

6. Select the actual white and black jersey colours, process a short representative clip first, then inspect bright, shadowed, distant, overlapping, and partly occluded players before processing the full match.

## Validation status

`python -m py_compile app.py src/tracking/tracker.py src/detection/player_detector.py` passed, and the included unit tests passed in the patch environment. The full video pipeline was not run here against your local weights and match clip, so no measured accuracy improvement is claimed. Evaluate ID switches, fragments, missed detections, duplicate boxes, and team-label errors on a manually checked sample before treating outputs as coach-grade evidence.
