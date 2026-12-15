"""Step 4b (fallback): link track IDs to real players ONE TRACK AT A TIME  ->  data/track_map.csv
Prefer step2c_tag_players.py (tag everyone in one frame). Use this to fill the gaps it left.
For each track you see the frame at that moment with a red circle on the player and the team's lineup on the right.
Type the JERSEY NUMBER and press Enter.
Keys:  0-9 = jersey number   Backspace = delete   Enter = confirm   a / d = same player earlier / later frame
       s = skip   u = back one   wheel = zoom (r = reset)   q = save & quit
--all  also asks about every track seen for >= 2 s (longest first) so the dashboard video can show more names.
Run again any time: it resumes from data/track_map.csv.
"""
import sys

import cv2
import numpy as np
import pandas as pd

import ui
from config import *


def todo_list(include_all=False):
    ev = pd.read_excel(XLSX, sheet_name="Events") if XLSX.exists() else pd.DataFrame(columns=["track_id", "team", "frame"])
    team_of = load_teams().set_index("track_id").team.to_dict()
    rows = []
    for _, r in ev.iterrows():
        rows.append((int(r.track_id), r.team, int(r.frame)))
        if pd.notna(r.get("receiver_track_id")) and int(r.receiver_track_id) in team_of:
            rows.append((int(r.receiver_track_id), team_of[int(r.receiver_track_id)], int(r.frame)))
    seen, out = set(), []
    for tid, team, f in sorted(rows, key=lambda t: t[2]):
        if tid not in seen:
            seen.add(tid); out.append((tid, team, f))
    if include_all:
        ppl = pd.read_csv(TRACKS)
        ppl = ppl[ppl.entity_type.isin(PLAYER_TYPES)].groupby("track_id").frame.agg(["size", "min"])
        for tid in ppl[ppl["size"] >= 60].sort_values("size", ascending=False).index:
            if int(tid) not in seen and team_of.get(int(tid)) in TEAM_NAMES:
                seen.add(int(tid)); out.append((int(tid), team_of[int(tid)], int(ppl.at[tid, "min"])))
    return out


def render(win, cap, Hinv, frame_no, xy, tid, team, lineup, typed, msg, pos, total, assigned, done_note):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
    ok, fr = cap.read()
    view = win.render(fr if ok else np.zeros((win.fh, win.fw, 3), np.uint8))
    px, py = cv2.perspectiveTransform(np.float32([[xy]]), Hinv)[0, 0]          # where this player stands in the video
    vx, vy = win.to_view(px, py)
    r = int(max(16, 36 * win.k))
    cv2.circle(view, (vx, vy), r, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.line(view, (vx, vy), (vx, vy - int(4 * r)), (0, 0, 255), 3, cv2.LINE_AA)
    ui.tag(view, vx - 40, vy - int(4 * r), f"track {tid}", (0, 0, 255), 0.7)
    panel = win.new_panel()
    y = ui.put_lines(panel, [("IDENTIFY PLAYER", ui.YELLOW, .75), f"{pos} / {total}   {team}{done_note}", (f"jersey: {typed}_", ui.GREEN, .95)])
    if msg:
        y = ui.put_lines(panel, [(msg, (0, 128, 255), .55)], y)
    y += 4
    for _, p in lineup.iterrows():
        if y > panel.shape[0] - 60:
            break
        used = p.player_id in assigned.values()
        ui.text(panel, f"{int(p.jersey_number):>2}  {p.player_name[:19]}  {str(p.position)[:3]}", (12, y), 0.55, ui.GREY if used else ui.WHITE, outline=False)
        y += 24
    ui.put_lines(panel, [("Enter ok | s skip | u back | a/d frame | q save", ui.GREY, .46), ("wheel zoom, r reset", ui.GREY, .46)], panel.shape[0] - 56)
    return view, panel


def main():
    if not CALIB.exists():
        raise SystemExit("Run step0_calibrate.py first.")
    H, _ = cv2.findHomography(np.float32(PIXEL_PTS), np.float32(PITCH_PTS))
    ref = np.linalg.inv(H)           # pitch -> pixels of the calibration frame (the camera may have moved since: boxes in tracks.csv are exact)
    lineups = load_lineups()
    tr = pd.read_csv(TRACKS)
    pl = tr[tr.entity_type.isin(PLAYER_TYPES)]
    has_boxes = {"bx1", "by1", "bx2", "by2"} <= set(tr.columns)
    todo = todo_list("--all" in sys.argv)
    assigned = pd.read_csv(TRACK_MAP).set_index("track_id").player_id.to_dict() if TRACK_MAP.exists() else {}
    cap = cv2.VideoCapture(str(VIDEO))
    win = ui.Window("identify player", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def save():
        rows = []
        for t, pid in assigned.items():
            p = lineups[lineups.player_id == pid].iloc[0]
            rows.append(dict(track_id=t, player_id=pid, team=p.team, jersey_number=p.jersey_number, player_name=p.player_name, source="tagged"))
        pd.DataFrame(rows, columns=["track_id", "player_id", "team", "jersey_number", "player_name", "source"]).to_csv(TRACK_MAP, index=False)

    i, typed, msg, state_frame = 0, "", "", {}
    while 0 <= i < len(todo):
        tid, team, f0 = todo[i]
        g = pl[pl.track_id == tid].sort_values("frame")
        if g.empty:
            i += 1; continue
        fr_list = g.frame.values
        cur = state_frame.get(tid, fr_list[np.abs(fr_list - f0).argmin()])
        row = g[g.frame == cur].iloc[0]
        if has_boxes:                               # exact place in the video: foot point of the stored box
            xy_pix = ((row.bx1 + row.bx2) / 2, row.by2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(cur))
            Hinv = np.eye(3)
            xy = xy_pix
        else:
            Hinv, xy = ref, (row.x, row.y)
        line = lineups[lineups.team == team].sort_values("jersey_number")
        done = f"  -> {assigned[tid]}" if tid in assigned else ""
        view, panel = render(win, cap, Hinv, cur, xy, tid, team, line, typed, msg, i + 1, len(todo), assigned, done)
        win.show(view, panel)
        k = cv2.waitKey(40) & 0xFF
        if k == 255:
            continue
        msg = ""
        if win.zoom_key(k, reset=ord("r")):
            continue
        if ord("0") <= k <= ord("9") and len(typed) < 2:
            typed += chr(k)
        elif k == 8:
            typed = typed[:-1]
        elif k == 13 and typed:
            m = line[line.jersey_number == int(typed)]
            if m.empty:
                msg = f"no {team} player with jersey {typed}"
            else:
                assigned[tid] = int(m.player_id.iloc[0]); save(); typed = ""; i += 1
        elif k in (ord("a"), ord("d")):
            j = int(np.clip(np.where(fr_list == cur)[0][0] + (-10 if k == ord("a") else 10), 0, len(fr_list) - 1))
            state_frame[tid] = fr_list[j]
        elif k == ord("s"):
            typed = ""; i += 1
        elif k == ord("u"):
            typed = ""; i = max(0, i - 1)
        elif k == ord("q"):
            break
    win.close(); save()
    print(f"saved {len(assigned)} track->player links -> {TRACK_MAP}\nNow rebuild: step 5 in the app, or  python step2_build_events_spadl.py  &&  python step3_dashboard.py")


if __name__ == "__main__":
    main()
