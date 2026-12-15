import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "data" / "raw_video.mp4"
LINEUPS = ROOT / "data" / "lineups.csv"          # used as-is for the Lineups sheet
TRACKS = ROOT / "data" / "tracks.csv"            # frame, period, time_sec, entity_type, track_id, x, y
TEAMS = ROOT / "data" / "track_teams.csv"        # written by step 1: track_id, team
KITS_JSON = ROOT / "data" / "kits.json"          # written by step0b_pick_kits.py (hand-picked kit colours)
COLORS = ROOT / "data" / "track_colors.csv"      # written by step 1: median kit colour per track
THUMBS = ROOT / "data" / "track_thumbs.npz"      # written by step 1: one crop per track (for team_check.png)
TRACK_MAP = ROOT / "data" / "track_map.csv"      # OPTIONAL manual map: track_id, player_id
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
XLSX = OUT / "match_data.xlsx"
DASH = OUT / "match_dashboard.png"

# ---- Pitch: StatsBomb-style 120 x 80 (matches your tracks.csv) ----
PITCH_L, PITCH_W = 120.0, 80.0
SPADL_L, SPADL_W = 105.0, 68.0

# ---- Homography: pixel points from outputs/frame_0.png -> pitch coords ----
# FILL IN: 4+ pitch landmarks (corners, penalty-box corners, centre-circle points...)
# Created by:  python step0_calibrate.py   (click landmarks on outputs/frame_0.png)
CALIB = ROOT / "data" / "calibration.json"
PIXEL_PTS, PITCH_PTS = [], []
CALIB_FRAME = 0          # video frame the calibration points were clicked on (stored by step0)
if CALIB.exists():
    import json
    _c = json.loads(CALIB.read_text(encoding="utf-8"))
    PIXEL_PTS, PITCH_PTS = _c["pixel_pts"], _c["pitch_pts"]
    CALIB_FRAME = int(_c.get("frame", 0))

# ---- Camera motion (broadcast cameras pan/zoom; one clicked frame is only right while the camera is still) ----
CAM_COMPENSATE = True
CAM_SCALE = 0.5          # motion is estimated on a half-size image (faster)
CAM_MARGIN_X, CAM_MARGIN_Y = 0.08, 0.12   # ignore frame borders (scoreboard, logos, ads do not move with the pitch)
PITCH_MARGIN = 4.0       # drop detections further than this outside the pitch (no clamping)

# ---- Detection ----
import os
PLAYER_TYPES = ("player", "goalkeeper")      # entity_type values that are people on the pitch (referee is excluded)
# Detector. DEFAULT = generic YOLOv8 (person + sports ball): the tracking that tested best. The app can pass another
# model via PIPELINE_WEIGHTS: yolov8l.pt / yolov8x.pt (slower, stronger) or the path of your own trained weights.
YOLO_WEIGHTS = os.environ.get("PIPELINE_WEIGHTS") or "yolov8m.pt"
TRACK_IOU = 0.7          # ultralytics default (the setting used in the earlier, better tracking)
PLAYER_CONF = 0.25
BALL_CONF = 0.05         # ball is tiny; low threshold + big imgsz, filtered later
BALL_IMGSZ = 1280

# ---- Teams: names come from lineups.csv, so a new match only needs a new lineups.csv ----
import pandas as pd

LINEUP_COLS = ["player_id", "player_name", "jersey_number", "position", "team"]


def load_lineups():
    df = pd.read_csv(LINEUPS)
    missing = [c for c in LINEUP_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"lineups.csv is missing columns {missing} (found {list(df.columns)})")
    if df.team.nunique() != 2:
        raise SystemExit(f"lineups.csv must contain exactly 2 teams, found: {list(df.team.unique())}")
    return df


TEAM_NAMES = list(dict.fromkeys(load_lineups().team))        # first team listed = "team A"
TEAM_IDS = {t: i + 1 for i, t in enumerate(TEAM_NAMES)}
UNKNOWN_PLAYER = {t: -(i + 1) for i, t in enumerate(TEAM_NAMES)}   # negative = "not identified yet"

# ---- PER-MATCH SETTINGS (edit these when you change match) ----
# Kit colour of each team's OUTFIELD players. Names: yellow orange red maroon pink purple blue navy sky
# white grey black  (or a BGR tuple). Keepers/referees are handled separately, their colour is not needed.
KIT_COLORS = {"Brazil": "navy", "France": "white"}
# Direction of play in this clip: does the FIRST team in lineups.csv attack towards x = 120 (the right)?
FIRST_TEAM_ATTACKS_RIGHT = os.environ.get("PIPELINE_FIRST_TEAM_RIGHT", "0") == "1"   # the Streamlit panel sets this
ATTACK_RIGHT = {TEAM_NAMES[0]: FIRST_TEAM_ATTACKS_RIGHT, TEAM_NAMES[1]: not FIRST_TEAM_ATTACKS_RIGHT}

PICK_MAX_DIST = 110.0    # with hand-picked colours: max distance to the nearest picked colour, else "other"
KIT_MAX_DIST = 70.0      # max colour distance from a team's main colour cluster; further = keeper / referee ("other")
KEEPER_STILL = 5.0       # a keeper stays put: x-spread (std) of his track below this, inside the goal zone
KEEPER_ZONE = 22.0       # an "other" track standing within this distance of a goal line = that team's keeper

PALETTE = {  # name: (BGR for detection, hex for plots)
    "yellow": ((40, 210, 240), "#e6b800"), "orange": ((30, 130, 240), "#ff7f0e"),
    "red": ((40, 40, 210), "#d62728"), "maroon": ((50, 30, 110), "#800000"),
    "pink": ((180, 120, 240), "#e377c2"), "purple": ((150, 50, 110), "#7b2d8b"),
    "blue": ((200, 90, 30), "#1f4fd8"), "navy": ((110, 40, 20), "#10205f"),
    "sky": ((235, 180, 100), "#4fb3ff"), "white": ((225, 225, 225), "#9a9a9a"),
    "grey": ((130, 130, 130), "#555555"), "black": ((35, 35, 35), "#111111"),
}


def kit_bgr(v):
    return PALETTE[v][0] if isinstance(v, str) else tuple(v)


def team_color(team):
    """Plot colour of a team: its hand-picked shirt colour if step0b was run, else the KIT_COLORS name."""
    try:
        import json
        k = json.loads(KITS_JSON.read_text(encoding="utf-8"))
        v = [x["bgr"] for x in k["samples"] if x["team"] == team and x["role"] == "outfield"]
        if k.get("teams") == TEAM_NAMES and v:
            bl, gr, rd = (sorted(c)[len(c) // 2] for c in zip(*v))
            if 0.114 * bl + 0.587 * gr + 0.299 * rd > 200:      # near-white would vanish on a white plot
                return "#9a9a9a"
            return "#%02x%02x%02x" % (int(rd), int(gr), int(bl))
    except Exception:
        pass
    v = KIT_COLORS.get(team)
    return PALETTE[v][1] if isinstance(v, str) and v in PALETTE else "#777777"


TEAM_OVERRIDE = ROOT / "data" / "team_override.csv"   # OPTIONAL manual fixes: track_id,team  (team or "other")


def load_teams():
    t = pd.read_csv(TEAMS)
    if TEAM_OVERRIDE.exists():
        o = pd.read_csv(TEAM_OVERRIDE).set_index("track_id").team.to_dict()
        t["team"] = [o.get(i, x) for i, x in zip(t.track_id, t.team)]
    return t

# ---- Event inference (units = pitch units, ~1 m) ----
POSS_DIST = 2.0
MIN_POSS_FRAMES = 4
MAX_GAP_FRAMES = 60          # ball in transit longer than this = ball lost, no event
MAX_BALL_STEP = 3.0          # max ball jump per frame before it is treated as a false detection
INTERP_LIMIT = 15
SHOT_ZONE = 25.0             # distance from goal line
DRIBBLE_MIN = 5.0
