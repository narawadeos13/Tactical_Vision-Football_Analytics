"""Step 4: TAG ALL PLAYERS AT ONCE  ->  data/track_map.csv
One video frame opens with every detected player already boxed. Click a box, type the player's JERSEY NUMBER, Enter:
the name and position come from lineups.csv. Tag everyone you can see in this frame; the identity is then spread
automatically to the same player's other tracks (identity.py), so you do not have to identify each track.
Keys:  click = select a box     0-9 + Enter = tag it (then jumps to the next untagged box)    s = skip box
       x = remove tag of the selected box     u = undo last tag     a / d = frame -15 / +15     j / l = frame -90 / +90
       q = finish, spread identities and save
Options:  --frame N  start at frame N (default: the frame with the most visible players)
Run it again any time: earlier tags are kept.
"""
import sys

import cv2
import numpy as np
import pandas as pd

import identity
import ui
from config import *
from step4_dashboard_video import team_bgr
from viz import ascii_name

def best_frame(ppl):
    return int(ppl.groupby("frame").size().idxmax())


def main():
    tr = pd.read_csv(TRACKS)
    if not {"bx1", "by1", "bx2", "by2"} <= set(tr.columns):
        sys.exit("tracks.csv has no pixel boxes - run the tracking step (step 3) again first.")
    team_of = load_teams().set_index("track_id").team.to_dict()
    lineups = load_lineups()
    info = lineups.set_index("player_id")
    ppl = tr[tr.entity_type.isin(PLAYER_TYPES) & tr.track_id.map(team_of).isin(TEAM_NAMES)]
    if ppl.empty:
        sys.exit("No tracked team players found - run the tracking step first.")
    frames = np.sort(ppl.frame.unique())
    snap = lambda v: int(frames[np.abs(frames - v).argmin()])
    f = snap(int(sys.argv[sys.argv.index("--frame") + 1])) if "--frame" in sys.argv else best_frame(ppl)

    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    win = ui.Window("tag players", vw, vh)
    colors = team_bgr()
    tagged = {}
    if TRACK_MAP.exists():                                  # keep earlier hand tags (not the automatic ones)
        m = pd.read_csv(TRACK_MAP)
        if "source" in m.columns:
            m = m[m.source != "stitched"]
        tagged = {int(t): int(p) for t, p in zip(m.track_id, m.player_id)}

    st = {"sel": None, "typed": "", "msg": "", "click": None, "hist": []}
    win.handler = lambda ev, x, y: st.update(click=(x, y)) if ev == "down" else None

    while True:
        rows = ppl[ppl.frame == f]
        boxes = {int(r.track_id): (r.bx1, r.by1, r.bx2, r.by2) for r in rows.itertuples()}
        order = sorted(boxes, key=lambda t: boxes[t][0])
        nxt = lambda after: next((t for t in order[order.index(after) + 1:] + order[:order.index(after)] if t not in tagged), None) if after in order else None
        if st["sel"] not in boxes:
            st["sel"] = next((t for t in order if t not in tagged), order[0] if order else None)
        if st["click"]:
            cx, cy = st["click"]; st["click"] = None
            hits = [t for t in order if boxes[t][0] <= cx <= boxes[t][2] and boxes[t][1] <= cy <= boxes[t][3]]
            if hits:
                st["sel"] = min(hits, key=lambda t: (boxes[t][2] - boxes[t][0]) * (boxes[t][3] - boxes[t][1])); st["typed"] = ""

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, fr = cap.read()
        view = win.render(fr if ok else np.zeros((vh, vw, 3), np.uint8))
        taken = []                                            # name tags already placed (so they never overlap)
        for t in order:                                       # selected box is drawn last, so it is never hidden
            (x1, y1), (x2, y2) = win.to_view(boxes[t][0], boxes[t][1]), win.to_view(boxes[t][2], boxes[t][3])
            if t in tagged:
                cv2.rectangle(view, (x1, y1), (x2, y2), (0, 220, 0), 3)
                ui.tag(view, x1, y1, f"{int(info.at[tagged[t], 'jersey_number'])} {ascii_name(info.at[tagged[t], 'player_name']).split()[-1]}",
                       (0, 150, 0), 0.65, taken)
            elif t != st["sel"]:
                cv2.rectangle(view, (x1, y1), (x2, y2), colors[team_of[t]], 2)
                ui.tag(view, x1, y1, f"t{t}", colors[team_of[t]], 0.55, taken)
        if st["sel"] in boxes:
            t = st["sel"]
            (x1, y1), (x2, y2) = win.to_view(boxes[t][0], boxes[t][1]), win.to_view(boxes[t][2], boxes[t][3])
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 255), 4)
            ui.tag(view, x1, y1, f"t{t}  type jersey no.", (0, 200, 255), 0.7, taken)

        panel = win.new_panel()
        n_here = sum(t in tagged for t in order)
        y = ui.put_lines(panel, [("TAG PLAYERS", ui.YELLOW, .75), f"frame {f}    tagged here: {n_here} / {len(order)}"])
        if st["sel"] is not None:
            team = team_of[st["sel"]]
            y = ui.put_lines(panel, [(f"t{st['sel']}  -  {team}", colors[team], .7), (f"jersey: {st['typed']}_", ui.GREEN, .95)], y + 4)
            if st["msg"]:
                y = ui.put_lines(panel, [(st["msg"], (0, 128, 255), .55)], y)
            used = {p: t for t, p in tagged.items()}
            y += 4
            for _, p in lineups[lineups.team == team].sort_values("jersey_number").iterrows():
                if y > panel.shape[0] - 70:
                    break
                col = ui.GREY if p.player_id in used else ui.WHITE
                ui.text(panel, f"{int(p.jersey_number):>2}  {p.player_name[:19]}  {str(p.position)[:3]}"
                        + (f"  t{used[p.player_id]}" if p.player_id in used else ""), (12, y), 0.55, col, outline=False)
                y += 24
        ui.put_lines(panel, [("click box | digits+Enter tag | s skip | x clear | u undo", ui.GREY, .46),
                             ("a/d  j/l  change frame | wheel zoom, r reset | q finish", ui.GREY, .46)], panel.shape[0] - 58)
        win.show(view, panel)
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        st["msg"] = ""
        if win.zoom_key(k, reset=ord("r")):
            continue
        if ord("0") <= k <= ord("9") and len(st["typed"]) < 2:
            st["typed"] += chr(k)
        elif k == 8:
            st["typed"] = st["typed"][:-1]
        elif k == 13 and st["typed"] and st["sel"] is not None:
            team = team_of[st["sel"]]
            m = lineups[(lineups.team == team) & (lineups.jersey_number == int(st["typed"]))]
            if m.empty:
                st["msg"] = f"no {team} player with jersey {st['typed']}"
            else:
                pid = int(m.player_id.iloc[0])
                dup = [t for t, p in tagged.items() if p == pid and t in boxes and t != st["sel"]]
                if dup:
                    st["msg"] = f"already tagged on box t{dup[0]}"
                else:
                    tagged[st["sel"]] = pid; st["hist"].append(st["sel"]); st["typed"] = ""
                    n_ = nxt(st["sel"]); st["sel"] = st["sel"] if n_ is None else n_      # (track id 0 is valid: no "or")
        elif k == ord("s") and st["sel"] is not None:
            n_ = nxt(st["sel"]); st["typed"] = ""; st["sel"] = st["sel"] if n_ is None else n_
        elif k == ord("x") and st["sel"] in tagged:
            tagged.pop(st["sel"])
        elif k == ord("u") and st["hist"]:
            tagged.pop(st["hist"].pop(), None)
        elif k in (ord("a"), ord("d"), ord("j"), ord("l")):
            f = snap(f + {ord("a"): -15, ord("d"): 15, ord("j"): -90, ord("l"): 90}[k]); st["typed"] = ""
        elif k == ord("q"):
            break
    win.close()

    if not tagged:
        print("Nothing tagged - nothing saved.")
        return
    assign, source = identity.stitch(tr, team_of, tagged, lineups, fps)
    identity.save_map(assign, source, lineups)
    cov = identity.coverage(tr, team_of, assign)
    print(f"tagged {len(tagged)} boxes -> {len(assign)} tracks identified ({len(assign) - len(tagged)} spread automatically)")
    print(f"{cov:.0%} of team-player detections now have a name.  Saved -> {TRACK_MAP}")
    left = ppl[~ppl.track_id.isin(list(assign))].groupby("track_id").size().sort_values(ascending=False)
    if len(left):
        print(f"Still unidentified: {len(left)} tracks (longest: {', '.join(f't{t} ({n / fps:.0f}s)' for t, n in left.head(5).items())}).")
        print("Tag them in another frame (a / d / j / l to move, or --frame N), or press 'Fix the rest one by one'.")
    print("Next: rebuild events / render the dashboard video.")


if __name__ == "__main__":
    main()
