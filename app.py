"""Tactical AI - Football Analytics.
Video -> detections/tracks (YOLOv8 + ByteTrack) -> real pitch coordinates (clicked calibration + camera-motion compensation)
-> Events + SPADL + Lineups, player distance/speed in metres, charts and exports.
Run locally:  streamlit run app.py      (the calibration / colour / identification steps open a window on this computer)
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from analytics import (event_summary, heatmaps_image, load_run, player_table, plot_events, plot_positions, png_bytes, powerbi_export,
                       run_signature)

st.set_page_config(page_title="Tactical AI - Football Analytics", page_icon="⚽", layout="wide", initial_sidebar_state="expanded")


# -----------------------------------------------------------------------------
# Streamlit presentation layer (visual-only; analysis and pipeline logic unchanged)
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
  color-scheme: dark;
  --ink:#f3f7f5; --muted:#bdcbc4; --panel:#14211c; --panel2:#1b2c24;
  --line:rgba(190,216,201,.19); --lime:#d0f477; --mint:#70e0b2;
}
html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
.stApp { background:radial-gradient(ellipse at 78% 0%,rgba(68,130,96,.16),transparent 34%),#0b1410; color:var(--ink); }
[data-testid="stHeader"] { background:rgba(11,20,16,.94); }
.block-container { max-width:1500px; padding-top:2.1rem; padding-bottom:4rem; }
/* Global text: explicit high-contrast defaults prevent Streamlit's dark text on dark panels. */
.stApp, .stApp p, .stApp span, .stApp label, .stApp li,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stText"],
[data-testid="stCaptionContainer"], .stCaption, small { color:#e5eee9; }
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3, [data-testid="stMarkdownContainer"] h4 { color:#f6faf7 !important; letter-spacing:-.035em; }
[data-testid="stMarkdownContainer"] h3 { margin-top:1.15rem; }
.stApp a { color:#c9f477 !important; }
.stApp code, .stApp pre { color:#e9f5ed !important; background:#17251e !important; }
.stApp [data-testid="stCaptionContainer"] p { color:#bdcbc4 !important; }
/* Sidebar */
[data-testid="stSidebar"] { background:linear-gradient(180deg,#14221b 0%,#0e1913 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#e8f0eb; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { color:#f6faf7 !important; }
/* Inputs and selection controls */
.stTextInput label, .stTextArea label, .stNumberInput label, .stSelectbox label,
.stMultiSelect label, .stRadio label, .stCheckbox label, .stSlider label,
.stFileUploader label, .stDateInput label, .stTimeInput label { color:#e8f0eb !important; font-weight:650; }
.stTextInput input, .stTextArea textarea, .stNumberInput input,
.stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div,
[data-baseweb="input"] input { color:#f5faf6 !important; background:#1b2b23 !important; border-color:#52675a !important; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color:#aebeb4 !important; opacity:1; }
[data-baseweb="select"] span, [data-baseweb="select"] input { color:#f5faf6 !important; }
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"], [role="option"] { background:#1b2b23 !important; color:#f4f8f5 !important; }
[role="option"] *, [data-baseweb="menu"] * { color:#f4f8f5 !important; }
.stRadio [role="radiogroup"] label, .stCheckbox label, .stToggle label { color:#e8f0eb !important; }
.stFileUploader section { background:#1b2b23 !important; border:1px dashed #647b6b !important; }
.stFileUploader section *, .stFileUploader small, .stFileUploader [data-testid="stFileUploaderDropzoneInstructions"] { color:#e5eee9 !important; }
.stFileUploader button { background:#304638 !important; color:#ffffff !important; border:1px solid #718c78 !important; }
/* Metrics, buttons, tabs and data */
[data-testid="stMetric"] { background:linear-gradient(145deg,#20352a,#17271f); border:1px solid var(--line); border-radius:16px; padding:17px 18px; box-shadow:0 12px 30px rgba(0,0,0,.12); }
[data-testid="stMetricLabel"] { color:#c0d0c5 !important; font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; font-weight:800; }
[data-testid="stMetricValue"] { color:var(--lime) !important; font-weight:800; letter-spacing:-.04em; }
[data-testid="stMetricDelta"] { color:#dce9e1 !important; }
.stButton>button, .stDownloadButton>button { border-radius:11px; border:1px solid rgba(208,244,119,.35); background:linear-gradient(135deg,#d0f477,#a9d85c); color:#142016 !important; font-weight:800; min-height:2.8rem; transition:all .18s ease; }
.stButton>button *, .stDownloadButton>button * { color:#142016 !important; }
.stButton>button:hover, .stDownloadButton>button:hover { border-color:#e5ffad; transform:translateY(-1px); box-shadow:0 8px 24px rgba(170,220,85,.16); }
.stButton>button[kind="secondary"] { background:#263b30 !important; color:#f0f6f1 !important; border:1px solid #536b5b; }
.stButton>button[kind="secondary"] * { color:#f0f6f1 !important; }
.stTabs [data-baseweb="tab-list"] { gap:7px; background:#14221b; border:1px solid var(--line); padding:7px; border-radius:14px; }
.stTabs [data-baseweb="tab"] { border-radius:9px; color:#c1d0c6 !important; font-weight:700; padding:10px 16px; }
.stTabs [data-baseweb="tab"] * { color:inherit !important; }
.stTabs [aria-selected="true"] { background:#304a39 !important; color:#e0ff9b !important; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--lime); }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:13px; overflow:hidden; }
[data-testid="stDataFrame"] *, [data-testid="stTable"] * { color:#edf4ef; }
[data-testid="stExpander"] { background:#192920; border:1px solid #43594a; border-radius:13px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color:#edf5ef !important; }
[data-testid="stAlert"] { border-radius:12px; border:1px solid var(--line); }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color:#f1f6f2 !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] { background:var(--lime); }
.stSlider [data-testid="stTickBar"] * { color:#d4e0d8 !important; }
hr { border-color:var(--line); }
/* Hero and section hierarchy */
.tactical-hero { position:relative; overflow:hidden; padding:30px 34px; margin:0 0 24px; border-radius:22px; border:1px solid rgba(180,220,195,.22); background:linear-gradient(112deg,#203d2d,#12251b 62%,#1c3828); box-shadow:0 22px 55px rgba(0,0,0,.22); }
.tactical-hero:after { content:' '; position:absolute; width:360px;height:360px;right:-70px;top:-180px;border:1px solid rgba(208,244,119,.24);border-radius:50%;box-shadow:0 0 0 35px rgba(208,244,119,.035),0 0 0 75px rgba(208,244,119,.025); }
.hero-kicker { color:var(--lime) !important; font:500 11px 'DM Mono',monospace; letter-spacing:.22em; text-transform:uppercase; }
.hero-title { color:#f5faf6 !important; font-size:clamp(30px,4vw,48px); line-height:1.05; font-weight:800; letter-spacing:-.065em; margin:12px 0 10px; }
.hero-title span { color:var(--lime) !important; }
.hero-sub { color:#d0ddd4 !important; font-size:14px; max-width:760px; line-height:1.7; }
.hero-foot { display:flex; gap:9px; flex-wrap:wrap; margin-top:22px; }
.hero-chip { border:1px solid rgba(208,244,119,.3); background:rgba(208,244,119,.09); color:#e8f3dd !important; padding:7px 11px; border-radius:99px; font:11px 'DM Mono',monospace; letter-spacing:.04em; }
.section-eyebrow { color:var(--mint) !important; font:500 10px 'DM Mono',monospace; letter-spacing:.2em; text-transform:uppercase; margin-bottom:5px; }
@media(max-width:760px){.block-container{padding:1rem}.tactical-hero{padding:23px}.hero-title{font-size:31px}}
</style>""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / "match_auto_pipeline"
DATA, OUT = PIPE / "data", PIPE / "outputs"
LINEUP_COLS = ["player_id", "player_name", "jersey_number", "position", "team"]
MATCH_FILES = ["calibration.json", "kits.json", "tracks.csv", "track_teams.csv", "track_colors.csv",
               "track_thumbs.npz", "track_map.csv", "team_override.csv"]
DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- helpers
def have(name):
    return (DATA / name).exists() or (OUT / name).exists()


def archive_match():
    """Move the previous match's calibration, colours, tracks and outputs aside so nothing leaks into the next match."""
    dest = DATA / "archive" / time.strftime("match_%Y%m%d_%H%M%S")
    moved = False
    for src in [DATA / n for n in MATCH_FILES] + [p for p in OUT.glob("*") if p.is_file()]:
        if src.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dest / src.name)
            moved = True
    return moved


def launch(script, env, *args):
    """Open one of the interactive OpenCV tools in its own window (does not block the app)."""
    subprocess.Popen([sys.executable, script, *args], cwd=PIPE, env={**os.environ, **env})


def run_steps(steps, env, done_msg):
    box, log = st.empty(), []
    for script, args in steps:
        log.append(f"$ python {script} {' '.join(args)}")
        p = subprocess.Popen([sys.executable, "-u", script, *args], cwd=PIPE, env={**os.environ, **env},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            if line.strip():
                log.append(line.rstrip()[-220:])
                box.code("\n".join(log[-16:]))
        if p.wait() != 0:
            st.error(f"`{script}` failed - see the log above.")
            return False
    st.success(done_msg)
    return True


@st.cache_data(show_spinner=False)
def cached_run(sig):
    return load_run(PIPE)


@st.cache_data(show_spinner=False)
def cached_players(sig, _run):
    return player_table(_run)


# ----------------------------------------------------------------------------- sidebar: inputs
with st.sidebar:
    st.markdown("<div class='section-eyebrow'>TACTICAL VISION / CONTROL ROOM</div>", unsafe_allow_html=True)
    st.header("Match setup")
    st.subheader("1. Files")
    uploaded_video = st.file_uploader("Match clip", type=["mp4", "avi", "mov"],
                                      help="Use one continuous camera shot (no cuts / replays) for best pitch mapping.")
    lineups_file = st.file_uploader("Lineups CSV", type=["csv"], help="Columns: " + ", ".join(LINEUP_COLS) + ". Exactly 2 teams.")

    st.subheader("2. Detector")
    detector = st.radio("Model", ["Generic YOLOv8 (recommended)", "My own weights"], index=0,
                        help="Generic = person + ball detector, downloaded automatically the first time.")
    if detector.startswith("Generic"):
        weights = st.selectbox("Size", ["yolov8m.pt", "yolov8l.pt", "yolov8x.pt"], index=0,
                               help="m = fast, l = better, x = best but slowest.")
    else:
        weights = st.text_input("Path to .pt weights", "models/player_detector.pt")

    if uploaded_video is not None:
        sig = f"{uploaded_video.name}:{uploaded_video.size}"
        sig_file = DATA / ".video_sig"
        if not sig_file.exists() or sig_file.read_text(encoding="utf-8") != sig:
            if sig_file.exists() and archive_match():
                st.info("New video: the previous match's calibration, colours and tracks were archived.")
            (DATA / "raw_video.mp4").write_bytes(uploaded_video.getbuffer())
            sig_file.write_text(sig, encoding="utf-8")
    if lineups_file is not None:
        try:
            lu = pd.read_csv(lineups_file)
            missing = [c for c in LINEUP_COLS if c not in lu.columns]
            if missing:
                st.error(f"Lineups: missing columns {missing}")
            elif lu.team.nunique() != 2:
                st.error(f"Lineups: exactly 2 teams needed, found {list(lu.team.unique())}")
            else:
                lu.to_csv(DATA / "lineups.csv", index=False)
        except Exception as exc:
            st.error(f"Could not read lineups: {exc}")

    lineups = pd.read_csv(DATA / "lineups.csv") if (DATA / "lineups.csv").exists() else None
    attack_right = False
    if lineups is not None:
        team_names = list(dict.fromkeys(lineups.team))
        st.subheader("3. This clip")
        attack_right = st.radio(f"{team_names[0]} attacks…", ["← the LEFT goal", "→ the RIGHT goal"], index=0,
                                help="Decides which goal each keeper defends, shot detection and the SPADL direction.").startswith("→")
    st.markdown("---")
    if st.button("🗂 Start a new match (archive current)"):
        st.success("Archived." if archive_match() else "Nothing to archive.")
        st.cache_data.clear()
    st.caption("Everything runs on this computer. No cloud GPU / API.")

ENV = {"PIPELINE_WEIGHTS": str(weights) if detector.startswith("Generic") else str(Path(str(weights)).expanduser().resolve()),
       "PIPELINE_FIRST_TEAM_RIGHT": "1" if attack_right else "0", "PYTHONIOENCODING": "utf-8"}

# ----------------------------------------------------------------------------- execution hub
st.markdown("""<section class="tactical-hero">
<div class="hero-kicker">MATCH INTELLIGENCE / COMPUTER VISION</div>
<div class="hero-title">TACTICAL <span>VISION</span></div>
<div class="hero-sub">A football analysis workspace built around player tracking, calibrated pitch coordinates, event intelligence and performance metrics. From raw match footage to actionable tactical insight.</div>
<div class="hero-foot"><span class="hero-chip">YOLOv8 + ByteTrack</span><span class="hero-chip">SPADL EVENTS</span><span class="hero-chip">PITCH MAPPING</span><span class="hero-chip">PLAYER PERFORMANCE</span></div>
</section>""", unsafe_allow_html=True)
st.markdown("<div class='section-eyebrow'>01 / Match workflow</div>", unsafe_allow_html=True)
st.markdown("### Execution hub")
st.markdown(f"{'✅' if have('calibration.json') else '⬜'} pitch calibrated  ·  {'✅' if have('kits.json') else '⬜'} kit colours  ·  "
            f"{'✅' if have('tracks.csv') else '⬜'} tracked  ·  {'✅' if have('track_map.csv') else '⬜'} players identified  ·  "
            f"{'✅' if have('match_data.xlsx') else '⬜'} events built")

if have("kits.json"):
    try:
        picked = {(x["team"], x["role"]) for x in json.loads((DATA / "kits.json").read_text(encoding="utf-8"))["samples"]}
    except Exception:
        picked = set()
    if not any(r == "keeper" for _, r in picked) or not any(r == "referee" for _, r in picked):
        st.warning("Kit picks have no goalkeeper and/or referee colour. Dark keeper and referee shirts can then be mistaken for "
                   "outfield players - run step 2 again and drag a box over each keeper and the referee too.")

if lineups is None or not (DATA / "raw_video.mp4").exists():
    st.info("Upload the match clip and the lineups CSV in the sidebar to begin.")
else:
    c1, c2, c3 = st.columns(3)
    if c1.button("1️⃣ Calibrate pitch", help="Window: pick a clear frame, click 6-10 pitch landmarks, press q."):
        launch("step0_calibrate.py", ENV)
        st.info("A window opened on this computer. Click the landmarks, press **q**, then press **Refresh**.")
    if c2.button("2️⃣ Pick kit colours", help="Window: drag boxes over shirts - both teams, keepers, referee. Press q."):
        launch("step0b_pick_kits.py", ENV)
        st.info("A window opened on this computer. Drag boxes over shirts, press **q**, then press **Refresh**.")
    with c3:
        n_test = st.number_input("Test frames (0 = whole clip)", 0, 5000, 0, 50, help="Try 150 first to check calibration quickly.")
        run_all = st.button("3️⃣ Track & build events", type="primary")
    d1, d2, d3, d4, d5 = st.columns(5)
    if d1.button("4️⃣ Tag players (all at once)",
                 help="Window: one frame, every player boxed. Click a box, type the jersey number, Enter. Names spread to the player's other tracks automatically."):
        launch("step2c_tag_players.py", ENV)
        st.info("A window opened on this computer. Click a box → type jersey number → Enter. Press **q** to finish, then **Rebuild** / **Render video**.")
    if d1.button("…fix the rest one by one", help="Window: asks about each track that is still unnamed, longest first. Press q whenever you are done."):
        launch("step2b_identify_players.py", ENV, "--all")
        st.info("A window opened on this computer. Type jersey numbers + Enter, **q** to save.")
    rebuild = d2.button("5️⃣ Rebuild events & charts")
    reteam = d3.button("🔁 Re-assign teams", help="After changing kit colours or team_override.csv - takes seconds, no video needed.")
    make_video = d4.button("🎬 Render dashboard video", help="Broadcast + tracked boxes, 2D pitch, team shape, running heatmaps. Takes a few minutes.")
    if d5.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()

    if run_all:
        if not have("calibration.json"):
            st.warning("Calibrate the pitch first (step 1).")
        elif not detector.startswith("Generic") and not Path(str(weights)).expanduser().exists():
            st.error(f"Weights not found: `{weights}`")
        else:
            a1 = ["--frames", str(int(n_test))] if n_test else []
            run_steps([("step1_track_pitch.py", a1), ("step2_build_events_spadl.py", []), ("step3_dashboard.py", [])], ENV, "Done.")
    if make_video:
        if not have("tracks.csv"):
            st.warning("Run step 3 first.")
        else:
            run_steps([("step4_dashboard_video.py", [])], ENV, "Dashboard video ready - see the 🎬 tab.")
    if rebuild or reteam:
        if not have("tracks.csv"):
            st.warning("Run step 3 first.")
        else:
            steps = ([("step1b_assign_teams.py", [])] if reteam else []) + [("step2_build_events_spadl.py", []), ("step3_dashboard.py", [])]
            run_steps(steps, ENV, "Rebuilt.")

# ----------------------------------------------------------------------------- results
sig = run_signature(PIPE)
run = cached_run(sig)
st.markdown("---")
if run is None:
    st.info("No results yet. Calibrate, pick kit colours, then run step 3.")
    st.stop()

rep = run["report"]
tp = run["tracks"]
tp = tp[tp.team.isin(run["teams"]) & (tp.entity_type != "ball")]
named = float(tp.player_id.notna().mean()) if len(tp) else 0.0
m = st.columns(6)
m[5].metric("Players named", f"{named:.0%}", help="Share of team-player detections linked to a lineup player (step 4).")
m[0].metric("Tracks with a team", rep.get("tracks_with_team", "—"))
m[1].metric("Ball seen", f"{rep['ball_coverage']:.0%}" if "ball_coverage" in rep else "—",
            help="Share of frames with a detected ball. Events need roughly 40%+.")
m[2].metric("Players on pitch", f"{rep['foot_points_on_pitch']:.0%}" if "foot_points_on_pitch" in rep else "—",
            help="Share of player foot points that land inside the pitch. Want > 90%; low = calibration problem.")
m[3].metric("Camera moved", f"{rep['camera_shift_px']:.0f} px" if "camera_shift_px" in rep else "—")
m[4].metric("Events", rep.get("events", "—"))
if rep.get("foot_points_on_pitch", 1) < 0.8:
    st.warning("Many players land OFF the pitch: re-do the calibration (pick a clearer frame, more landmarks) and check **Checks → calibration**.")
if rep.get("motion_steps") and rep.get("motion_fail_frames", 0) / rep["motion_steps"] > 0.2:
    st.warning("Camera motion could not be tracked on >20% of frames (cuts, replays or close-ups). Use one continuous shot.")
if rep.get("ball_coverage", 1) < 0.3:
    st.warning("The ball is rarely detected, so events will be sparse or missing.")

tab_pitch, tab_events, tab_players, tab_video, tab_checks, tab_export = st.tabs(
    ["🎯 Pitch view", "⚡ Events & SPADL", "🏃 Players", "🎬 Dashboard video", "✅ Checks", "📥 Export"])

with tab_pitch:
    left, right = st.columns(2)
    with left:
        st.markdown("**Original match feed**")
        if uploaded_video is not None:
            st.video(uploaded_video)
        elif (DATA / "raw_video.mp4").exists():
            st.video(str(DATA / "raw_video.mp4"))
        st.caption("Pitch coordinates follow the camera automatically (camera-motion compensation).")
    with right:
        dur = max(run["duration"], 0.1)
        t0, t1 = st.slider("Time window (s)", 0.0, dur, (max(0.0, dur - 5.0), dur), 0.1)
        mode = st.radio("View", ["Positions", "Heatmap"], horizontal=True)
        if mode == "Positions":
            o1, o2, o3 = st.columns(3)
            trails = o1.toggle("Movement trails", True)
            labels = o2.toggle("Jersey / track labels", True)
            shown = o3.multiselect("Teams", run["teams"], default=run["teams"])
            fig = plot_positions(run, t0, t1, shown, trails, labels)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
            st.caption("Real pitch (120 × 80 units ≈ 105 × 68 m). Labels are jersey numbers once players are identified, otherwise t<track id>.")
        else:
            img = heatmaps_image(run, t0, t1)
            st.image(img)
            st.download_button("📥 Download heatmaps (PNG)", png_bytes(img), "team_heatmaps.png", "image/png")
            st.caption("Where each team's players were during the selected time window.")

with tab_events:
    ev = run["events"]
    if ev.empty:
        st.info("No events yet. Events need the ball tracked across possessions - check the ball coverage above.")
    else:
        st.dataframe(event_summary(ev), hide_index=True)
        f1, f2 = st.columns(2)
        teams_sel = f1.multiselect("Teams", run["teams"], default=run["teams"], key="ev_teams")
        all_kinds = sorted(ev.event_type.unique())
        kinds = f2.multiselect("Event types", all_kinds, default=[k for k in ("pass", "dribble", "shot") if k in all_kinds] or all_kinds,
                               key="ev_kinds")
        sel = ev[ev.team.isin(teams_sel) & ev.event_type.isin(kinds)]
        a, b = st.columns([3, 2])
        with a:
            fig = plot_events(run, sel, kinds)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
            st.caption("Solid arrow = completed pass, dashed = lost, ★ = shot, number = player.")
        with b:
            st.markdown("**Actions by type**")
            st.bar_chart(sel.pivot_table(index="event_type", columns="team", values="event_id", aggfunc="count").fillna(0))
        tabs = st.tabs(["Events", "Actions (SPADL)", "Lineups"])
        with tabs[0]:
            st.dataframe(sel, hide_index=True)
        with tabs[1]:
            st.dataframe(run["spadl"], hide_index=True)
        with tabs[2]:
            st.dataframe(run["lineups"], hide_index=True)

with tab_players:
    pt = cached_players(sig, run)
    if pt.empty:
        st.info("Not enough tracked movement yet.")
    else:
        st.dataframe(pt, hide_index=True)
        st.markdown("**Distance covered (m)**")
        st.bar_chart(pt.head(15).set_index("player")["distance_m"])
        st.caption("Metres from pitch coordinates (tracking jumps > 11.5 m/s ignored). A player whose track broke into several IDs "
                   "shows once per ID until identified (step 4). Distance only counts time on camera.")

with tab_video:
    vid = OUT / "dashboard_video.mp4"
    if vid.exists():
        st.video(str(vid))
        st.download_button("📥 Download dashboard video (MP4)", vid.read_bytes(), "dashboard_video.mp4", "video/mp4")
        st.caption("Broadcast with tracked boxes · 2D pitch with team shape and size in metres · running heatmaps · match clock.")
    else:
        st.info("Press **🎬 Render dashboard video** above (needs step 3 to have run).")
    if (OUT / "team_heatmaps.png").exists():
        st.image(str(OUT / "team_heatmaps.png"), caption="Whole-clip team heatmaps")

with tab_checks:
    st.markdown("**Calibration check** - the green lines must sit on the real pitch lines at the start, middle and end of the clip.")
    for name, cap in [("calibration_qa.png", None), ("team_check.png", "Team check - each track's crop grouped by assigned team. "
                      "Wrong ones: fix in match_auto_pipeline/data/team_override.csv (track_id,team) and press Re-assign teams."),
                      ("kits_check.png", "Picked kit colours")]:
        if (OUT / name).exists():
            st.image(str(OUT / name), caption=cap)
    with st.expander("Run report"):
        st.json(rep)

with tab_export:
    x = OUT / "match_data.xlsx"
    if x.exists():
        st.download_button("📥 match_data.xlsx  (Events · Actions (SPADL) · Lineups)", x.read_bytes(), "match_data.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("📥 Tracking CSV for Power BI (pitch + metres + player identity)",
                       powerbi_export(run).to_csv(index=False).encode("utf-8"), "match_tracking.csv", "text/csv")
    if (OUT / "team_heatmaps.png").exists():
        st.download_button("📥 Team heatmaps PNG", (OUT / "team_heatmaps.png").read_bytes(), "team_heatmaps.png", "image/png")
    if (OUT / "dashboard_video.mp4").exists():
        st.download_button("📥 Dashboard video MP4", (OUT / "dashboard_video.mp4").read_bytes(), "dashboard_video.mp4", "video/mp4")
    if (OUT / "match_dashboard.png").exists():
        st.download_button("📥 Dashboard PNG", (OUT / "match_dashboard.png").read_bytes(), "match_dashboard.png", "image/png")
    with st.expander("Preview tracking data"):
        st.dataframe(powerbi_export(run).head(500), hide_index=True)
