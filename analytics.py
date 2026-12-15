"""Helpers for the Tactical AI app (no Streamlit inside): load a finished run, draw the real pitch, compute player stats."""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

matplotlib.rcParams["figure.max_open_warning"] = 0
sys.path.insert(0, str(Path(__file__).resolve().parent / "match_auto_pipeline"))
import viz   # noqa: E402  (shared drawing code: pitch + heatmaps)

PITCH_L, PITCH_W = 120.0, 80.0
M_X, M_Y = 105.0 / PITCH_L, 68.0 / PITCH_W          # pitch units -> metres
PEOPLE = ("player", "goalkeeper")
MAX_SPEED_MS = 11.5                                  # faster steps are tracking jumps, not running
FALLBACK_COLORS = ["#1f4fd8", "#d62728"]


# ------------------------------------------------------------------ loading
def run_signature(pipe: Path):
    """Changes whenever the pipeline writes a new result (used as the cache key)."""
    names = [pipe / "data" / n for n in ("tracks.csv", "track_teams.csv", "track_map.csv", "team_override.csv", "kits.json", "lineups.csv")]
    names += [pipe / "outputs" / n for n in ("match_data.xlsx", "run_report.json")]
    return tuple(p.stat().st_mtime if p.exists() else 0 for p in names)


def team_colors(pipe: Path, team_names):
    """Plot colour of each team = its hand-picked shirt colour (kits.json); near-white is drawn grey so it stays visible."""
    out = {t: FALLBACK_COLORS[i % 2] for i, t in enumerate(team_names)}
    kits = pipe / "data" / "kits.json"
    try:
        k = json.loads(kits.read_text(encoding="utf-8"))
        if k.get("teams") == list(team_names):
            for t in team_names:
                v = [s["bgr"] for s in k["samples"] if s["team"] == t and s["role"] == "outfield"]
                if v:
                    b, g, r = (float(np.median(c)) for c in zip(*v))
                    out[t] = "#9a9a9a" if 0.114 * b + 0.587 * g + 0.299 * r > 200 else "#%02x%02x%02x" % (int(r), int(g), int(b))
    except Exception:
        pass
    return out


def load_run(pipe: Path):
    """Everything the app shows, read from the pipeline's files. Returns None until tracking has been run."""
    d, o = pipe / "data", pipe / "outputs"
    if not ((d / "tracks.csv").exists() and (d / "track_teams.csv").exists() and (d / "lineups.csv").exists()):
        return None
    lineups = pd.read_csv(d / "lineups.csv")
    names = list(dict.fromkeys(lineups.team))
    teams = pd.read_csv(d / "track_teams.csv")
    if (d / "team_override.csv").exists():
        ov = pd.read_csv(d / "team_override.csv").set_index("track_id").team.to_dict()
        teams["team"] = [ov.get(i, t) for i, t in zip(teams.track_id, teams.team)]
    tracks = pd.read_csv(d / "tracks.csv").merge(teams, on="track_id", how="left")
    tracks["team"] = tracks.team.fillna("other")
    tracks.loc[tracks.entity_type == "ball", "team"] = "ball"
    tmap = pd.read_csv(d / "track_map.csv")[["track_id", "player_id"]] if (d / "track_map.csv").exists() else pd.DataFrame(columns=["track_id", "player_id"])
    info = lineups[["player_id", "player_name", "jersey_number", "position"]]
    tracks = tracks.merge(tmap, on="track_id", how="left").merge(info, on="player_id", how="left")
    x = o / "match_data.xlsx"
    events = pd.read_excel(x, sheet_name="Events") if x.exists() else pd.DataFrame()
    spadl = pd.read_excel(x, sheet_name="Actions (SPADL)") if x.exists() else pd.DataFrame()
    report = json.loads((o / "run_report.json").read_text(encoding="utf-8")) if (o / "run_report.json").exists() else {}
    return dict(tracks=tracks, events=events, spadl=spadl, lineups=lineups, teams=names, report=report,
                colors=team_colors(pipe, names), duration=float(tracks.time_sec.max()) if len(tracks) else 0.0)


# ------------------------------------------------------------------ pitch drawing (120 x 80, y down like the video)
def new_pitch(figsize=(10, 6.6)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#15803d"); ax.set_facecolor("#15803d")
    L, W, kw = PITCH_L, PITCH_W, dict(color="white", lw=1.8)
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], **kw)
    ax.plot([L / 2] * 2, [0, W], **kw)
    ax.add_patch(Circle((L / 2, W / 2), 10, fill=False, **kw))
    for x0, sgn in ((0, 1), (L, -1)):
        ax.plot([x0, x0 + sgn * 18, x0 + sgn * 18, x0], [18, 18, 62, 62], **kw)
        ax.plot([x0, x0 + sgn * 6, x0 + sgn * 6, x0], [30, 30, 50, 50], **kw)
        ax.add_patch(Circle((x0 + sgn * 12, W / 2), 0.5, color="white"))
        ax.plot([x0, x0 - sgn * 2, x0 - sgn * 2, x0], [36, 36, 44, 44], color="white", lw=1.4)
    ax.set_xlim(-4, L + 4); ax.set_ylim(W + 4, -4)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def _label(row):
    return str(int(row.jersey_number)) if pd.notna(row.get("jersey_number")) else f"t{int(row.track_id)}"


def plot_positions(run, t0, t1, teams, trails=False, labels=True):
    """Players at the end of the window (t1), optional movement trails across the window, ball in yellow."""
    fig, ax = new_pitch()
    tr = run["tracks"]
    win = tr[(tr.time_sec >= t0) & (tr.time_sec <= t1)]
    ppl = win[win.entity_type.isin(PEOPLE) & win.team.isin(teams)]
    if trails:
        for _, g in ppl.sort_values("frame").groupby("track_id"):
            if len(g) > 1:
                ax.plot(g.x, g.y, color=run["colors"].get(g.team.iloc[0], "#fff"), alpha=.45, lw=1.2, zorder=3)
    if len(ppl):
        last = ppl.sort_values("frame").groupby("track_id").tail(1)
        # only players seen close to the end of the window, otherwise they are no longer "on screen"
        last = last[last.time_sec >= ppl.time_sec.max() - 0.5]
        for team, g in last.groupby("team"):
            ax.scatter(g.x, g.y, s=240, c=run["colors"].get(team, "#e5e7eb"), edgecolors="white", linewidths=1.5, zorder=5, label=team)
            if labels:
                for _, r in g.iterrows():
                    ax.text(r.x, r.y, _label(r), ha="center", va="center", fontsize=7.5, color="white" if run["colors"].get(team) != "#9a9a9a" else "black", weight="bold", zorder=6)
    ball = win[win.entity_type == "ball"]
    if len(ball):
        b = ball.sort_values("frame").tail(1)
        ax.scatter(b.x, b.y, s=110, c="#facc15", edgecolors="black", zorder=7, label="ball")
    if trails and len(ball) > 1:
        bb = ball.sort_values("frame")
        ax.plot(bb.x, bb.y, color="#facc15", lw=1, alpha=.7, zorder=4)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper center", ncol=4, frameon=False, labelcolor="white", bbox_to_anchor=(.5, 1.04))
    return fig


def heatmaps_image(run, t0, t1, w=900, h=600):
    """Smooth heatmap of each team over the time window, stacked (same look as team_heatmaps.png). RGB image."""
    tr = run["tracks"]
    g = tr[(tr.time_sec >= t0) & (tr.time_sec <= t1) & tr.entity_type.isin(PEOPLE)]
    counts = {t: viz.heat_counts(g[g.team == t].x, g[g.team == t].y) for t in run["teams"]}
    return cv2.cvtColor(viz.stack_team_heatmaps(counts, w, h), cv2.COLOR_BGR2RGB)


def png_bytes(img_rgb):
    return cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def plot_events(run, ev, kinds=("pass", "dribble", "shot")):
    """Arrows for passes (solid = completed, dashed = lost), dribbles and shots, labelled with the player."""
    fig, ax = new_pitch()
    for _, r in ev[ev.event_type.isin(kinds)].iterrows():
        col = run["colors"].get(r.team, "white")
        ls = "--" if (r.event_type == "pass" and r.outcome != "success") else "-"
        if r.event_type == "shot":
            ax.scatter(r.start_x, r.start_y, marker="*", s=330, c=col, edgecolors="black", zorder=6)
        else:
            ax.annotate("", (r.end_x, r.end_y), (r.start_x, r.start_y),
                        arrowprops=dict(arrowstyle="->", color=col, alpha=.8, ls=ls, lw=1.6, shrinkA=0, shrinkB=0), zorder=4)
        who = f"{int(r.jersey_number)}" if pd.notna(r.get("jersey_number")) else f"t{int(r.track_id)}"
        ax.text(r.start_x, r.start_y - 1.6, who, fontsize=7.5, weight="bold", color="white", ha="center", zorder=7)
    return fig


# ------------------------------------------------------------------ stats
def event_summary(ev):
    if ev is None or ev.empty:
        return pd.DataFrame()
    rows = []
    for team, g in ev.groupby("team"):
        p = g[g.event_type == "pass"]
        rows.append({"team": team, "passes": len(p), "completed": int((p.outcome == "success").sum()),
                     "pass_accuracy_%": round(100 * (p.outcome == "success").mean(), 1) if len(p) else 0.0,
                     "dribbles": int((g.event_type == "dribble").sum()), "shots": int((g.event_type == "shot").sum()),
                     "interceptions": int((g.event_type == "interception").sum())})
    return pd.DataFrame(rows)


def movement_table(run):
    """Distance / speed per tracked person in METRES (pitch coordinates). Tracker jumps (> 11.5 m/s) are ignored.
    A player whose track was broken into several IDs appears once per ID until identified in step 2b."""
    tr = run["tracks"]
    ppl = tr[tr.entity_type.isin(PEOPLE) & tr.team.isin(run["teams"])]
    rows = []
    for tid, g in ppl.sort_values("frame").groupby("track_id"):
        if len(g) < 10:
            continue
        x = g.x.rolling(5, center=True, min_periods=1).median().values * M_X
        y = g.y.rolling(5, center=True, min_periods=1).median().values * M_Y
        dt, d = np.diff(g.time_sec.values), np.hypot(np.diff(x), np.diff(y))
        ok = (dt > 0) & (dt <= 0.5) & (d / np.where(dt > 0, dt, 1) <= MAX_SPEED_MS)
        if not ok.any():
            continue
        v = d[ok] / dt[ok]
        first = g.iloc[0]
        rows.append({"track_id": int(tid), "team": first.team, "role": first.entity_type,
                     "player": f"{int(first.jersey_number)} {first.player_name}" if pd.notna(first.jersey_number) else f"track {int(tid)}",
                     "player_id": first.player_id, "seconds_seen": round(float(g.time_sec.max() - g.time_sec.min()), 1),
                     "distance_m": round(float(d[ok].sum()), 1), "dt_s": float(dt[ok].sum()),
                     "top_speed_kmh": round(float(np.percentile(v, 95)) * 3.6, 1)})
    return pd.DataFrame(rows)


def player_table(run):
    """One row per identified player (their tracks merged); unidentified tracks stay one row per track ID."""
    m = movement_table(run)
    if m.empty:
        return m
    key = m.player_id.where(m.player_id.notna(), -m.track_id)
    out = (m.groupby(key).agg(player=("player", "first"), team=("team", "first"), role=("role", "first"), tracks=("track_id", "nunique"),
                              seconds_seen=("seconds_seen", "sum"), distance_m=("distance_m", "sum"), dt_s=("dt_s", "sum"),
                              top_speed_kmh=("top_speed_kmh", "max")).reset_index(drop=True))
    out["avg_speed_kmh"] = (3.6 * out.distance_m / out.dt_s.where(out.dt_s > 0)).round(1)
    out["distance_m"] = out.distance_m.round(0)
    return out.drop(columns="dt_s").sort_values("distance_m", ascending=False).reset_index(drop=True)


def powerbi_export(run):
    """tracks.csv + team + player identity + metres, ready for Power BI."""
    t = run["tracks"].copy()
    t["x_m"], t["y_m"] = (t.x * M_X).round(2), (t.y * M_Y).round(2)
    return t
