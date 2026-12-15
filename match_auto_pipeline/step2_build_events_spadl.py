"""Step 2: tracks.csv + track_teams.csv + lineups.csv -> outputs/match_data.xlsx
Sheets: Events | Actions (SPADL) | Lineups   (SPADL columns match your reference workbook)
"""
import json

import numpy as np
import pandas as pd

from config import *

TYPE_ID = {"pass": 0, "interception": 10, "shot": 11, "dribble": 21}
RESULT_ID = {"fail": 0, "success": 1}
SPADL_COLS = ["game_id", "original_event_id", "action_id", "period_id", "time_seconds", "team_id", "player_id",
              "player_name", "jersey_number", "track_id", "start_x", "start_y", "end_x", "end_y", "type_id", "type_name", "result_id", "result_name",
              "bodypart_id", "bodypart_name", "receiver_track_id", "receiver_player_id"]
EVENT_COLS = ["event_id", "period", "frame", "time_sec", "team", "team_id", "player_id", "player_name",
              "jersey_number", "position", "track_id", "event_type", "outcome", "start_x", "start_y", "end_x", "end_y",
              "receiver_track_id", "receiver_player_id"]


def load():
    tr = pd.read_csv(TRACKS)
    teams = load_teams()
    fps = tr.frame.max() / max(tr.time_sec.max(), 1e-9)
    pl = tr[tr.entity_type.isin(PLAYER_TYPES)].merge(teams, on="track_id", how="inner")
    pl = pl[pl.team.isin(TEAM_NAMES)]            # drop referees / unassigned tracks

    frames = pd.RangeIndex(tr.frame.min(), tr.frame.max() + 1)
    raw = tr[tr.entity_type == "ball"].drop_duplicates("frame").set_index("frame").sort_index()
    coverage = len(raw) / len(frames)

    # speed gate: drop ball detections that teleport (false positives: socks, lines, spectators)
    keep, last = [], None
    for f, r in raw.iterrows():
        if last is None or np.hypot(r.x - last[1], r.y - last[2]) <= MAX_BALL_STEP * max(f - last[0], 1) + 2:
            keep.append(f); last = (f, r.x, r.y)
    ball = raw.loc[keep, ["x", "y"]].reindex(frames)
    ball = ball.interpolate(limit=INTERP_LIMIT, limit_area="inside")
    ball = ball.rolling(5, center=True, min_periods=1).median().where(ball.notna())
    ball["x"] = ball.x.clip(0, PITCH_L); ball["y"] = ball.y.clip(0, PITCH_W)
    return pl, ball, fps, coverage


def possession_frames(pl, ball):
    out = {}
    for f, g in pl.groupby("frame"):
        bx, by = ball.at[f, "x"], ball.at[f, "y"]
        if np.isnan(bx):
            continue
        d = np.hypot(g.x.values - bx, g.y.values - by)
        j = d.argmin()
        if d[j] <= POSS_DIST:
            out[f] = int(g.track_id.values[j])
    return pd.Series(out, dtype="float").reindex(ball.index)


def segments(poss):
    segs, cur, start, prev = [], None, None, None

    def close():
        if cur is not None and not np.isnan(cur) and prev - start + 1 >= MIN_POSS_FRAMES:
            segs.append((int(cur), start, prev))

    for f, tid in poss.items():
        if tid != cur and not (np.isnan(tid) and (cur is None or np.isnan(cur))):
            close(); cur, start = tid, f
        prev = f
    close()
    merged = []
    for s in segs:
        if merged and merged[-1][0] == s[0]:
            merged[-1] = (s[0], merged[-1][1], s[2])
        else:
            merged.append(s)
    return merged


def attacking_zone(team, x):
    return x >= PITCH_L - SHOT_ZONE if ATTACK_RIGHT[team] else x <= SHOT_ZONE


def build_events(segs, ball, team_of, who, fps):
    ev = []

    def add(frame, team, tid, typ, outcome, sx, sy, ex, ey, rtid=None):
        pid, name, jersey, pos = who(tid, team)
        rpid = who(rtid, team_of[rtid])[0] if rtid is not None and rtid in team_of else None
        ev.append(dict(period=1, frame=int(frame), time_sec=round(frame / fps, 2), team=team,
                       team_id=TEAM_IDS[team], player_id=pid, player_name=name, jersey_number=jersey, position=pos,
                       track_id=int(tid),
                       event_type=typ, outcome=outcome, start_x=sx, start_y=sy, end_x=ex, end_y=ey,
                       receiver_track_id=rtid, receiver_player_id=rpid))

    for i, (tid, f0, f1) in enumerate(segs):
        team = team_of[tid]
        sx, sy, ex, ey = ball.at[f0, "x"], ball.at[f0, "y"], ball.at[f1, "x"], ball.at[f1, "y"]
        if np.hypot(ex - sx, ey - sy) >= DRIBBLE_MIN:
            add(f0, team, tid, "dribble", "success", sx, sy, ex, ey)
        if i + 1 == len(segs):
            continue
        ntid, g0, _ = segs[i + 1]
        if g0 - f1 > MAX_GAP_FRAMES or np.isnan(ball.at[g0, "x"]) or np.isnan(ex):
            continue                                      # ball lost in between
        tx, ty = ball.at[g0, "x"], ball.at[g0, "y"]
        nteam = team_of[ntid]
        if nteam == team:
            add(f1, team, tid, "pass", "success", ex, ey, tx, ty, ntid)
        elif attacking_zone(team, ex):
            add(f1, team, tid, "shot", "fail", ex, ey, tx, ty, ntid)
        else:
            add(f1, team, tid, "pass", "fail", ex, ey, tx, ty, ntid)
            add(g0, nteam, ntid, "interception", "success", tx, ty, tx, ty)

    df = pd.DataFrame(ev, columns=EVENT_COLS[1:])
    df = df.sort_values(["frame"], kind="stable").reset_index(drop=True)
    df.insert(0, "event_id", range(1, len(df) + 1))
    for c in ("receiver_track_id", "receiver_player_id", "jersey_number"):
        df[c] = df[c].astype("Int64")
    return df


def to_spadl(ev):
    a = ev.copy()
    for c in ("start_x", "end_x"):
        a[c] = a[c] * SPADL_L / PITCH_L
    for c in ("start_y", "end_y"):
        a[c] = a[c] * SPADL_W / PITCH_W
    for team, right in ATTACK_RIGHT.items():          # SPADL: every team attacks left -> right
        if not right:
            m = a.team == team
            a.loc[m, ["start_x", "end_x"]] = SPADL_L - a.loc[m, ["start_x", "end_x"]]
            a.loc[m, ["start_y", "end_y"]] = SPADL_W - a.loc[m, ["start_y", "end_y"]]
    s = pd.DataFrame({
        "game_id": 1, "original_event_id": a.event_id, "action_id": range(len(a)), "period_id": a.period,
        "time_seconds": a.time_sec, "team_id": a.team_id, "player_id": a.player_id,
        "player_name": a.player_name, "jersey_number": a.jersey_number, "track_id": a.track_id,
        "start_x": a.start_x.round(2), "start_y": a.start_y.round(2),
        "end_x": a.end_x.round(2), "end_y": a.end_y.round(2),
        "type_id": a.event_type.map(TYPE_ID), "type_name": a.event_type,
        "result_id": a.outcome.map(RESULT_ID), "result_name": a.outcome,
        "bodypart_id": 0, "bodypart_name": "foot", "receiver_track_id": a.receiver_track_id,
        "receiver_player_id": a.receiver_player_id})
    return s[SPADL_COLS]


def main():
    lineups = load_lineups()
    info = lineups.set_index("player_id")
    tmap = pd.read_csv(TRACK_MAP).set_index("track_id").player_id.to_dict() if TRACK_MAP.exists() else {}

    def who(tid, team):
        pid = tmap.get(tid, UNKNOWN_PLAYER[team])
        if pid in info.index:                       # exactly the lineups.csv values
            r = info.loc[pid]
            return pid, r.player_name, int(r.jersey_number), r.position
        return pid, f"Unidentified ({team})", None, ""

    pl, ball, fps, cov = load()
    print(f"ball coverage after cleaning: {ball.x.notna().mean():.1%} of frames (raw detections: {cov:.1%})")
    if ball.x.notna().mean() < 0.3:
        print("WARNING: too few ball positions for reliable events. Re-run step 1 (better ball detection).")

    team_of = pl.groupby("track_id").team.first().to_dict()
    segs = segments(possession_frames(pl, ball))
    ev = build_events(segs, ball, team_of, who, fps)
    spadl = to_spadl(ev)

    with pd.ExcelWriter(XLSX, engine="openpyxl") as xw:
        ev.to_excel(xw, sheet_name="Events", index=False)
        spadl.to_excel(xw, sheet_name="Actions (SPADL)", index=False)
        lineups.to_excel(xw, sheet_name="Lineups", index=False)
    ident = ev.jersey_number.notna().mean() if len(ev) else 0
    print(f"actions credited to a lineup player: {ident:.0%}  (run step2b_identify_players.py to raise this)")
    rp = OUT / "run_report.json"
    if rp.exists():
        rep = json.loads(rp.read_text(encoding="utf-8"))
        rep.update(events=int(len(ev)), identified_pct=round(float(ident), 3), ball_after_cleaning=round(float(ball.x.notna().mean()), 3))
        rp.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"{len(segs)} possession segments -> {len(ev)} events/actions -> {XLSX}")


if __name__ == "__main__":
    main()
