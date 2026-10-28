import json
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except ImportError:
    px = None

from src.tracking.tracker import process_video, summarize_tracking, player_track_summary, team_shape_snapshot

# Keep the team's existing Streamlit layout and visual structure.
st.set_page_config(
    page_title="Tactical AI - Football Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "player_detector.pt"

for key, default in {
    "processing_complete": False,
    "tracking_data": None,
    "summary_stats": {},
    "annotated_video_path": None,
    "run_metadata": {},
    "last_upload_name": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("⚙️ Pipeline Configuration")
    st.subheader("1. Asset Inputs")
    uploaded_video = st.file_uploader(
        "Upload Match Clip", type=["mp4", "avi", "mov"],
        help="Upload football match footage. Processing runs on this computer.",
    )

    weight_options = [str(DEFAULT_WEIGHTS), "Custom Path..."]
    model_weights = st.selectbox("YOLOv8 Model Weights", options=weight_options, index=0)
    if model_weights == "Custom Path...":
        model_weights = st.text_input("Enter weights path", str(DEFAULT_WEIGHTS))

    frame_skip = st.slider(
        "Frame Sampling Rate", min_value=1, max_value=10, value=2,
        help="Run detection on every Nth frame. Larger values are faster but may miss brief actions.",
    )

    st.markdown("---")
    st.subheader("2. Team Colors & Clustering")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        team_1_color = st.color_picker("Team 1 Jersey", "#F5F5F5")
    with col_t2:
        team_2_color = st.color_picker("Team 2 Jersey", "#161616")

    st.markdown("---")
    st.subheader("3. Processing Device")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except Exception:
        cuda_available = False
    device_choice = st.selectbox("Inference device", ["Auto", "CPU", "NVIDIA GPU"], index=0)
    if device_choice == "NVIDIA GPU" and not cuda_available:
        st.warning("CUDA is not available in this Python environment. Choose Auto or CPU.")
    device = 0 if device_choice == "NVIDIA GPU" and cuda_available else ("cpu" if device_choice == "CPU" else None)
    st.caption("Local processing only. No cloud GPU/API is required.")


def draw_pitch(df=None, show_heatmap=False, show_trails=False, show_connections=False):
    """Preserves the original pitch panel; plotted positions are normalized image locations."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    fig.patch.set_facecolor("#15803d")
    ax.set_facecolor("#15803d")
    ax.plot([0, 105, 105, 0, 0], [0, 0, 68, 68, 0], color="white", lw=2)
    ax.plot([52.5, 52.5], [0, 68], color="white", lw=2)
    ax.add_patch(plt.Circle((52.5, 34), 9.15, color="white", fill=False, lw=2))
    ax.plot([0, 16.5, 16.5, 0], [13.84, 13.84, 54.16, 54.16], color="white", lw=2)
    ax.plot([105, 88.5, 88.5, 105], [13.84, 13.84, 54.16, 54.16], color="white", lw=2)
    ax.plot([0, -2, -2, 0], [30.34, 30.34, 37.66, 37.66], color="white", lw=1.5)
    ax.plot([105, 107, 107, 105], [30.34, 30.34, 37.66, 37.66], color="white", lw=1.5)
    ax.set_xlim(-5, 110)
    ax.set_ylim(-5, 73)
    ax.axis("off")

    if df is not None and not df.empty:
        plot_df = df[df["class_name"].isin(["player", "goalkeeper"])].copy()
        if not plot_df.empty:
            # Normalized frame coordinates are mapped to the panel for visualization only.
            plot_df["plot_x"] = plot_df["normalized_x"] * 105
            plot_df["plot_y"] = (1 - plot_df["normalized_y"]) * 68
            if show_heatmap:
                ax.hexbin(plot_df["plot_x"], plot_df["plot_y"], gridsize=20, cmap="YlOrRd", alpha=0.7, mincnt=1)
            else:
                team_colors = {"Team 1": team_1_color, "Team 2": team_2_color, "Unknown": "#E5E7EB"}
                for team, group in plot_df.groupby("team"):
                    ax.scatter(group["plot_x"], group["plot_y"], c=team_colors.get(team, "#E5E7EB"),
                               s=85, edgecolors="white", linewidths=1, label=team, zorder=5)
                    if show_connections and team in ("Team 1", "Team 2") and len(group) >= 2:
                        # Connect nearby observed positions in image-space order. This visualises
                        # spacing only; it does not infer tactical roles or calibrated pitch lines.
                        pts = group[["plot_x", "plot_y"]].to_numpy(dtype=float)
                        remaining = list(range(len(pts)))
                        order = [remaining.pop(0)]
                        while remaining:
                            last = pts[order[-1]]
                            nxt = min(remaining, key=lambda idx: float(np.linalg.norm(pts[idx] - last)))
                            order.append(nxt)
                            remaining.remove(nxt)
                        ordered = pts[order]
                        ax.plot(ordered[:, 0], ordered[:, 1], color=team_colors.get(team, "#E5E7EB"),
                                alpha=0.65, lw=1.5, linestyle="--", zorder=2)
                if show_trails:
                    for track_id, group in plot_df[plot_df["track_id"] >= 0].sort_values("timestamp_sec").groupby("track_id"):
                        if len(group) > 1:
                            ax.plot(group["normalized_x"] * 105, (1 - group["normalized_y"]) * 68,
                                    color="#FDE68A", alpha=0.65, lw=1.3, zorder=3)
    return fig


st.title("⚽ Tactical Vision: Real-Time Football Analytics")
st.caption("AI-powered object tracking and image-relative tactical analysis — no pitch calibration or metre estimates")
st.markdown("### 🚀 Execution Hub")
col_btn1, col_btn2, col_stat = st.columns([1.5, 1.2, 5])
with col_btn1:
    run_pipeline = st.button("▶ Run Tactical Analysis", type="primary", use_container_width=True)
with col_btn2:
    stop_pipeline = st.button("⏹ Clear Results", use_container_width=True)
progress_bar = st.empty()
log_container = st.empty()

if stop_pipeline:
    st.session_state.processing_complete = False
    st.session_state.tracking_data = None
    st.session_state.summary_stats = {}
    st.session_state.annotated_video_path = None
    st.session_state.run_metadata = {}
    st.rerun()

if run_pipeline:
    if uploaded_video is None:
        st.warning("⚠️ Please upload a match video clip in the sidebar first.")
    elif not Path(str(model_weights)).expanduser().exists():
        st.error(f"Model weights not found: `{model_weights}`. Check the path or select Custom Path.")
    else:
        st.session_state.processing_complete = False
        st.session_state.tracking_data = None
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_video.getbuffer())
                input_path = tmp.name
            def update_progress(fraction, frame_idx, total_frames):
                progress_bar.progress(fraction, text=f"Processing frame {frame_idx + 1} / {total_frames or '?'}")
            log_container.info("Loading the existing detector and processing sampled video frames…")
            df, annotated_path, metadata = process_video(
                input_path,
                weights_path=str(Path(model_weights).expanduser()),
                frame_skip=frame_skip,
                team1_hex=team_1_color,
                team2_hex=team_2_color,
                device=device,
                progress_callback=update_progress,
            )
            st.session_state.tracking_data = df
            st.session_state.summary_stats = summarize_tracking(df)
            st.session_state.annotated_video_path = annotated_path
            st.session_state.run_metadata = metadata
            st.session_state.processing_complete = True
            st.session_state.last_upload_name = uploaded_video.name
            progress_bar.progress(1.0, text="Analysis complete")
            if df.empty:
                log_container.warning("Processing completed, but the model returned no detections above the configured thresholds.")
            else:
                log_container.success("✅ Analysis complete. All displayed metrics are calculated from actual detections.")
        except Exception as exc:
            log_container.error(f"Analysis failed: {exc}")
        finally:
            try:
                os.unlink(input_path)
            except (OSError, UnboundLocalError):
                pass

# 4. Dual View Visual Analytics — original two-column structure retained.
st.markdown("---")
st.subheader("🎥 Visual Analytics & Radar Board")
col_left, col_right = st.columns([1, 1])
with col_left:
    st.markdown("**Original Match Feed (Broadcast View)**")
    if uploaded_video:
        st.video(uploaded_video)
    else:
        st.info("Upload a video in the sidebar to preview.")
    if st.session_state.annotated_video_path and Path(st.session_state.annotated_video_path).exists():
        st.markdown("**AI Annotated Output**")
        st.video(st.session_state.annotated_video_path)
        with open(st.session_state.annotated_video_path, "rb") as f:
            st.download_button("📥 Download Annotated MP4", f.read(), Path(st.session_state.annotated_video_path).name, "video/mp4")

with col_right:
    st.markdown("**Tactical 2D Pitch View (image-relative; not to scale)**")
    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    with col_c1:
        enable_heatmap = st.toggle("Heatmap", value=False)
    with col_c2:
        show_trails = st.toggle("Movement Trails", value=False)
    with col_c3:
        show_connections = st.toggle("Team Connections", value=False,
                                     help="Connect nearby observed positions to inspect spacing; this is not role detection.")
    with col_c4:
        available_ids = []
        if isinstance(st.session_state.tracking_data, pd.DataFrame) and not st.session_state.tracking_data.empty:
            available_ids = sorted(int(x) for x in st.session_state.tracking_data.loc[st.session_state.tracking_data["track_id"] >= 0, "track_id"].unique())
        selected_player = st.multiselect("Filter ID", options=available_ids, default=[])

    data = st.session_state.tracking_data
    if st.session_state.processing_complete and isinstance(data, pd.DataFrame) and not data.empty:
        # Filters are derived from actual detections.
        filter_cols = st.columns(3)
        with filter_cols[0]:
            team_options = ["All"] + sorted(data["team"].dropna().astype(str).unique().tolist())
            selected_team = st.selectbox("Team / class group", team_options)
        with filter_cols[1]:
            max_time = float(data["timestamp_sec"].max()) if not data.empty else 0.0
            time_range = st.slider("Time range (seconds)", 0.0, max(0.1, max_time), (0.0, max(0.1, max_time)), 0.1)
        with filter_cols[2]:
            min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.25, 0.05)
        filtered = data[(data["timestamp_sec"] >= time_range[0]) & (data["timestamp_sec"] <= time_range[1]) & (data["confidence"] >= min_conf)].copy()
        if selected_team != "All":
            filtered = filtered[filtered["team"] == selected_team]
        if selected_player:
            filtered = filtered[filtered["track_id"].isin(selected_player)]
        st.pyplot(draw_pitch(filtered, enable_heatmap, show_trails, show_connections), clear_figure=True)
        st.caption("The pitch panel maps normalized screen coordinates onto a pitch-shaped canvas for visual comparison. It is not calibrated to real pitch locations or metres.")
    else:
        st.pyplot(draw_pitch(), clear_figure=True)
        st.info("Run analysis to populate the visualisation with detected tracks.")

# 5. Player & Team Analytics — added without changing the existing dashboard layout.
st.markdown("---")
st.subheader("📊 Player & Team Analytics")
chart_data = st.session_state.tracking_data
if st.session_state.processing_complete and isinstance(chart_data, pd.DataFrame) and not chart_data.empty:
    people_all = chart_data[chart_data["class_name"].isin(["player", "goalkeeper"]) & (chart_data["track_id"] >= 0)].copy()
    team_chart_col, player_chart_col = st.columns(2)
    with team_chart_col:
        st.markdown("**Team comparison**")
        team_counts = (people_all.groupby("team").agg(
            detection_rows=("track_id", "size"), unique_tracks=("track_id", "nunique"),
            mean_confidence=("confidence", "mean")
        ).reset_index())
        if not team_counts.empty:
            if px:
                fig_team = px.bar(team_counts, x="team", y=["detection_rows", "unique_tracks"], barmode="group",
                                  title="Observed detections and track IDs", labels={"value":"Count", "variable":"Measure"})
                st.plotly_chart(fig_team, use_container_width=True)
            else:
                st.bar_chart(team_counts.set_index("team")[["detection_rows", "unique_tracks"]])
            st.caption("Detection rows are sampled observations, not player counts or possession share. The custom ByteTrack settings keep tracks alive longer through short occlusions; ID switches and fragmented tracks may still occur.")
        else:
            st.info("No tracked player detections are available for team comparison.")
    with player_chart_col:
        st.markdown("**Most-observed player tracks**")
        track_summary = player_track_summary(people_all)
        if not track_summary.empty:
            top_players = track_summary.head(12).sort_values("detections", ascending=True)
            if px:
                fig_players = px.bar(top_players, x="detections", y=top_players["track_id"].astype(str), color="team",
                                     orientation="h", title="Top 12 tracks by sampled detections",
                                     labels={"y":"Track ID", "detections":"Detection rows"},
                                     color_discrete_map={"Team 1": team_1_color, "Team 2": team_2_color, "Unknown": "#9CA3AF"})
                st.plotly_chart(fig_players, use_container_width=True)
            else:
                st.bar_chart(top_players.set_index(top_players["track_id"].astype(str))["detections"])
        else:
            st.info("No valid player track IDs are available yet.")

    st.markdown("**Player-specific slicers**")
    slicer_cols = st.columns(4)
    with slicer_cols[0]:
        analytics_team = st.selectbox("Analytics team", ["All"] + sorted(people_all["team"].dropna().astype(str).unique().tolist()), key="analytics_team")
    with slicer_cols[1]:
        analytics_ids = sorted(int(x) for x in people_all["track_id"].unique())
        analytics_player = st.selectbox("Player track ID", ["All"] + analytics_ids, key="analytics_player")
    with slicer_cols[2]:
        analytics_time_max = max(float(people_all["timestamp_sec"].max()), 0.1)
        analytics_time = st.slider("Analytics time window (s)", 0.0, analytics_time_max, (0.0, analytics_time_max), 0.1, key="analytics_time")
    with slicer_cols[3]:
        analytics_conf = st.slider("Analytics minimum confidence", 0.0, 1.0, 0.4, 0.05, key="analytics_conf")

    sliced = people_all[(people_all["timestamp_sec"] >= analytics_time[0]) &
                        (people_all["timestamp_sec"] <= analytics_time[1]) &
                        (people_all["confidence"] >= analytics_conf)].copy()
    if analytics_team != "All":
        sliced = sliced[sliced["team"] == analytics_team]
    if analytics_player != "All":
        sliced = sliced[sliced["track_id"] == int(analytics_player)]

    stat_cols = st.columns(4)
    stat_cols[0].metric("Filtered detection rows", f"{len(sliced):,}")
    stat_cols[1].metric("Track IDs in selection", int(sliced["track_id"].nunique()))
    stat_cols[2].metric("Mean detection confidence", f"{sliced['confidence'].mean():.2f}" if not sliced.empty else "—")
    stat_cols[3].metric("Frames represented", int(sliced["frame_index"].nunique()))

    if not sliced.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Detection activity over time**")
            activity = sliced.assign(time_bin=(sliced["timestamp_sec"] // 5 * 5).astype(int)).groupby(["time_bin", "team"]).size().reset_index(name="detections")
            if px:
                st.plotly_chart(px.line(activity, x="time_bin", y="detections", color="team", markers=True,
                                        title="Detections per 5-second bin", labels={"time_bin":"Time (s)"},
                                        color_discrete_map={"Team 1": team_1_color, "Team 2": team_2_color, "Unknown":"#9CA3AF"}), use_container_width=True)
            else:
                st.line_chart(activity.pivot(index="time_bin", columns="team", values="detections").fillna(0))
        with c2:
            st.markdown("**Image-relative distribution**")
            if px:
                fig_scatter = px.scatter(sliced, x="normalized_x", y="normalized_y", color="team", hover_data=["track_id", "timestamp_sec", "confidence"],
                                         title="Observed player locations (screen coordinates)",
                                         color_discrete_map={"Team 1": team_1_color, "Team 2": team_2_color, "Unknown":"#9CA3AF"})
                fig_scatter.update_yaxes(autorange="reversed", title="Vertical screen position")
                fig_scatter.update_xaxes(title="Horizontal screen position")
                st.plotly_chart(fig_scatter, use_container_width=True)
            else:
                st.scatter_chart(sliced, x="normalized_x", y="normalized_y", color="team")

        st.markdown("**Work rate and image-space speed (estimated)**")
        # Calculate movement only from consecutive observations of the same track. Large jumps
        # are excluded; results remain pixels/second because the camera/pitch are not calibrated.
        movement_rows = []
        for tid, track in sliced.sort_values("timestamp_sec").groupby("track_id"):
            track = track.sort_values("timestamp_sec")
            if len(track) < 2:
                continue
            xy = track[["center_x", "center_y"]].to_numpy(dtype=float)
            ts = track["timestamp_sec"].to_numpy(dtype=float)
            delta_xy = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            delta_t = np.diff(ts)
            valid = (delta_t > 0) & (delta_xy <= 0.18 * np.hypot(
                float(track["frame_width"].iloc[0]), float(track["frame_height"].iloc[0])))
            if not valid.any():
                continue
            speeds = delta_xy[valid] / delta_t[valid]
            movement_rows.append({
                "track_id": int(tid),
                "team": track["team"].mode().iloc[0] if not track["team"].mode().empty else "Unknown",
                "observations": int(len(track)),
                "observed_duration_sec": round(float(ts.max() - ts.min()), 2),
                "image_movement_px": round(float(delta_xy[valid].sum()), 1),
                "mean_image_speed_px_s": round(float(np.mean(speeds)), 2),
                "peak_image_speed_px_s": round(float(np.max(speeds)), 2),
            })
        movement_df = pd.DataFrame(movement_rows)
        if not movement_df.empty:
            movement_cols = st.columns(3)
            movement_cols[0].metric("Tracks with movement samples", int(len(movement_df)))
            movement_cols[1].metric("Mean image speed", f"{movement_df['mean_image_speed_px_s'].mean():.1f} px/s")
            movement_cols[2].metric("Total observed movement", f"{movement_df['image_movement_px'].sum():,.0f} px")
            if px:
                st.plotly_chart(px.bar(movement_df.sort_values("image_movement_px", ascending=False).head(15),
                                       x="track_id", y="image_movement_px", color="team",
                                       title="Top observed tracks by image-space movement",
                                       labels={"track_id":"Track ID", "image_movement_px":"Movement (pixels)"},
                                       color_discrete_map={"Team 1": team_1_color, "Team 2": team_2_color, "Unknown":"#9CA3AF"}),
                                use_container_width=True)
            st.dataframe(movement_df.sort_values("image_movement_px", ascending=False),
                         use_container_width=True, hide_index=True)
            st.caption("These are image-space estimates, not physical distance or km/h. Camera pan/zoom, perspective, occlusion and ID switches can distort them.")
        else:
            st.info("Not enough valid consecutive observations to estimate movement for the selected filters.")

        st.markdown("**Attacking / middle / defensive screen zones (proxy only)**")
        st.caption("The video frame is divided into three horizontal screen zones. These are not true pitch thirds unless camera orientation and pitch mapping are verified.")
        zone_df = sliced.copy()
        zone_df["screen_zone"] = pd.cut(zone_df["normalized_x"], bins=[-0.001, 1/3, 2/3, 1.001],
                                        labels=["Left screen third", "Middle screen third", "Right screen third"])
        zone_counts = zone_df.groupby(["team", "screen_zone"], observed=False).size().reset_index(name="observations")
        if px and not zone_counts.empty:
            st.plotly_chart(px.bar(zone_counts, x="screen_zone", y="observations", color="team", barmode="group",
                                   title="Player observations by screen zone",
                                   color_discrete_map={"Team 1": team_1_color, "Team 2": team_2_color, "Unknown":"#9CA3AF"}),
                            use_container_width=True)
        elif not zone_counts.empty:
            st.dataframe(zone_counts, use_container_width=True, hide_index=True)

        st.markdown("**Selected track profile**")
        selected_summary = player_track_summary(sliced)
        if not selected_summary.empty:
            st.dataframe(selected_summary, use_container_width=True, hide_index=True)
    else:
        st.info("No rows match these analytics filters. Broaden the time, confidence, team, or player selection.")
else:
    st.info("Run analysis to unlock player-specific and team-specific charts.")

# 6. Metrics & Export — only actual pipeline results.
st.markdown("---")
st.subheader("📈 Match Summary & Export")
summary = st.session_state.summary_stats or {}
m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Unique Player Tracks", summary.get("unique_tracks", 0))
with m2:
    st.metric("Actual Detection Rows", summary.get("detections", 0))
with m3:
    st.metric("Observed Image Movement", f"{summary.get('image_movement_px', 0.0):,.1f} px")
st.caption(f"Median tracked-player image speed: {summary.get('median_image_speed_px_sec', 0.0):,.2f} px/s. This is screen-space movement only, not a physical speed estimate.")
st.caption("Movement and speed are image-space estimates. Speed is computed from timestamped detections, using median step speed and rejecting long gaps/large jumps. Neither is metres or real-world player speed. Track IDs can still fragment or switch.")

if st.session_state.processing_complete:
    details = st.session_state.run_metadata
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Team 1 Detections", summary.get("team1_detections", 0))
    c2.metric("Team 2 Detections", summary.get("team2_detections", 0))
    c3.metric("Referee Detections", summary.get("referee_detections", 0))
    c4.metric("Ball Detections", summary.get("ball_detections", 0))
    with st.expander("Processing details and limitations"):
        st.json(details)
        st.write("Team assignment is a jersey-colour similarity heuristic and should be checked against the selected team colours. A referee predicted as a player by the detector cannot always be corrected by class thresholds alone.")

if isinstance(st.session_state.tracking_data, pd.DataFrame) and not st.session_state.tracking_data.empty:
    export_df = st.session_state.tracking_data.copy()
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Tracking CSV (Power BI)", csv_bytes, "match_tracking.csv", "text/csv")
    json_bytes = json.dumps({"metadata": st.session_state.run_metadata, "detections": export_df.replace({np.nan: None}).to_dict(orient="records")}, indent=2).encode("utf-8")
    st.download_button("📥 Download Tracking JSON", json_bytes, "match_tracking.json", "application/json")
    with st.expander("Preview detection data"):
        st.dataframe(export_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Team Shape Snapshot (Image-Relative)")
    shape_df = team_shape_snapshot(data)
    if shape_df.empty:
        st.info("Not enough tracked player detections to estimate team shape.")
    else:
        st.caption("Latest sampled frame only. Spreads and centroids are percentages of the video frame, not pitch measurements. Tactical line roles are not automatically inferred.")
        st.dataframe(shape_df, use_container_width=True, hide_index=True)

    st.subheader("Player Track Analysis")
    track_summary = player_track_summary(data)
    if track_summary.empty:
        st.info("No persistent player track IDs available for player-level analysis.")
    else:
        st.dataframe(track_summary, use_container_width=True, hide_index=True)
else:
    st.info("No tracking rows yet. Run analysis to enable data exports.")
