"""Step 3: match_data.xlsx + tracks.csv -> outputs/match_dashboard.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle, Circle

import cv2

import viz
from config import *

COL = {t: team_color(t) for t in TEAM_NAMES}


def draw_pitch(ax):
    ax.add_patch(Rectangle((0, 0), PITCH_L, PITCH_W, fill=False, lw=1.5))
    ax.plot([PITCH_L / 2] * 2, [0, PITCH_W], "k", lw=1)
    ax.add_patch(Circle((PITCH_L / 2, PITCH_W / 2), 10, fill=False, lw=1))
    for x0 in (0, PITCH_L - 18):
        ax.add_patch(Rectangle((x0, 18), 18, 44, fill=False, lw=1))
    ax.set_xlim(-2, PITCH_L + 2); ax.set_ylim(PITCH_W + 2, -2)
    ax.set_aspect("equal"); ax.axis("off")


def lab(r):
    return f"{int(r.jersey_number)}" if pd.notna(r.get("jersey_number")) else f"t{r.track_id}"


JERSEY = {}


def rlab(r):
    if pd.notna(r.get("receiver_player_id")) and int(r.receiver_player_id) in JERSEY:
        return str(JERSEY[int(r.receiver_player_id)])
    return f"t{int(r.receiver_track_id)}" if pd.notna(r.get("receiver_track_id")) else ""


def arrows(ax, df, ls="-"):
    for _, r in df.iterrows():
        ax.annotate("", (r.end_x, r.end_y), (r.start_x, r.start_y),
                    arrowprops=dict(arrowstyle="->", color=COL[r.team], alpha=.6, ls=ls))
        ax.text(r.start_x, r.start_y, lab(r), fontsize=8, color="k", weight="bold")
        if pd.notna(r.get("receiver_track_id")):
            ax.text(r.end_x, r.end_y, rlab(r), fontsize=7, color="dimgray")


def main():
    ev = pd.read_excel(XLSX, sheet_name="Events")
    JERSEY.update(pd.read_excel(XLSX, sheet_name="Lineups").set_index("player_id").jersey_number.to_dict())
    tr = pd.read_csv(TRACKS)
    pl = tr[tr.entity_type.isin(PLAYER_TYPES)].merge(load_teams(), on="track_id")
    pl = pl[pl.team.isin(TEAM_NAMES)]

    fig, ax = plt.subplots(2, 3, figsize=(21, 11))
    fig.suptitle(f"{TEAM_NAMES[0]} vs {TEAM_NAMES[1]} — video-derived match dashboard", fontsize=18, weight="bold")

    for k, team in enumerate(TEAM_NAMES):
        a = ax[0, k]; draw_pitch(a)
        g = pl[pl.team == team]
        a.hist2d(g.x, g.y, bins=[24, 16], range=[[0, PITCH_L], [0, PITCH_W]], cmap="YlOrRd", alpha=.8)
        a.set_title(f"{team} — player density")

    a = ax[0, 2]; draw_pitch(a); a.set_title("Passes (solid = completed, dashed = lost)")
    p = ev[ev.event_type == "pass"]
    arrows(a, p[p.outcome == "success"]); arrows(a, p[p.outcome == "fail"], "--")

    a = ax[1, 0]; draw_pitch(a); a.set_title("Dribbles (→) and shots (★)")
    arrows(a, ev[ev.event_type == "dribble"])
    s = ev[ev.event_type == "shot"]
    a.scatter(s.start_x, s.start_y, marker="*", s=300, c=[COL[t] for t in s.team], edgecolor="k", zorder=5)
    for _, r in s.iterrows():
        a.text(r.start_x + 1.5, r.start_y - 1.5, lab(r), fontsize=9, weight="bold")

    a = ax[1, 1]
    if len(ev):
        c = ev.pivot_table(index="event_type", columns="team", values="event_id", aggfunc="count").fillna(0)
        c.plot.bar(ax=a, color=[COL[t] for t in c.columns], rot=0)
    a.set_title("Actions by type"); a.set_xlabel("")

    a = ax[1, 2]
    if len(ev):
        ev["block"] = (ev.time_sec // 10 * 10).astype(int)
        q = ev.groupby(["block", "team"]).size().unstack(fill_value=0)
        (q.div(q.sum(axis=1), axis=0) * 100).plot.bar(stacked=True, ax=a, color=[COL[t] for t in q.columns], rot=0)
    a.set_title("Share of actions per 10 s (possession proxy)"); a.set_ylabel("%"); a.set_xlabel("seconds")

    counts = {t: viz.heat_counts(pl[pl.team == t].x, pl[pl.team == t].y) for t in TEAM_NAMES}
    cv2.imwrite(str(OUT / "team_heatmaps.png"), viz.stack_team_heatmaps(counts))
    print(f"Saved {OUT / 'team_heatmaps.png'}")
    plt.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(DASH, dpi=130)
    print(f"Saved {DASH}")


if __name__ == "__main__":
    main()
