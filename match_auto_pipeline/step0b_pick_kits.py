"""Step 0b: pick the kit colours by hand -> data/kits.json   (run once per match, after step0)

The frame fills your screen (same frame picker / --frame N / --image options as step0_calibrate.py).
For each group in turn, DRAG A BOX over the SHIRT (chest area) of a player of that group, 3-6 players each:
    <Team A> outfield, <Team A> goalkeeper, <Team B> outfield, <Team B> goalkeeper, referee.
Mouse wheel = zoom, right-drag = pan (zoom in on small players first!).
Keys:  Enter / n = next group    s = skip this group (keeper not visible)    u = undo last box    q = finish
At least one outfield box per team is required; keeper and referee boxes are optional but strongly recommended.
"""
import json

import cv2
import numpy as np

import ui
from config import *
from step0_calibrate import get_frame

ROLE_COLOR = {"outfield": (0, 255, 0), "keeper": (0, 165, 255), "referee": (255, 0, 255)}


def box_color(frame, x1, y1, x2, y2):
    """Mean shirt colour of a dragged box, grass pixels removed (same recipe step1 uses on each track)."""
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    keep = ~((hsv[:, 0] > 35) & (hsv[:, 0] < 85) & (hsv[:, 1] > 60))
    px = crop.reshape(-1, 3)[keep]
    if len(px) < 10:
        px = crop.reshape(-1, 3)
    return [float(v) for v in px.mean(axis=0)]


def steps():
    out = []
    for t in TEAM_NAMES:
        out.append((t, "outfield", f"{t}: OUTFIELD players"))
        out.append((t, "keeper", f"{t}: GOALKEEPER"))
    out.append((None, "referee", "REFEREE"))
    return out


def main():
    frame, _ = get_frame()
    win = ui.Window("pick kits", frame.shape[1], frame.shape[0])
    S = steps()
    st = {"i": 0, "samples": [], "down": None, "cur": None}

    def on_mouse(ev, x, y):
        if ev == "down":
            st["down"], st["cur"] = (x, y), (x, y)
        elif ev == "move" and st["down"]:
            st["cur"] = (x, y)
        elif ev == "up" and st["down"]:
            (x1, y1), (x2, y2) = st["down"], (x, y)
            st["down"] = st["cur"] = None
            x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
            if x2 - x1 < 3 or y2 - y1 < 3 or st["i"] >= len(S):
                return
            c = box_color(frame, int(x1), int(y1), int(x2), int(y2))
            if c:
                team, role, _ = S[st["i"]]
                st["samples"].append(dict(team=team, role=role, bgr=c, step=st["i"], rect=[x1, y1, x2, y2]))

    win.handler = on_mouse
    while st["i"] < len(S):
        view, panel = win.render(frame), win.new_panel()
        for s in st["samples"]:
            (a, b), (c, d) = win.to_view(s["rect"][0], s["rect"][1]), win.to_view(s["rect"][2], s["rect"][3])
            cv2.rectangle(view, (a, b), (c, d), ROLE_COLOR[s["role"]], 2)
        if st["down"]:
            cv2.rectangle(view, win.to_view(*st["down"]), win.to_view(*st["cur"]), (255, 255, 255), 1)
        n = sum(s["step"] == st["i"] for s in st["samples"])
        team, role, label = S[st["i"]]
        y = ui.put_lines(panel, [("PICK KIT COLOURS", ui.YELLOW, .75), f"group {st['i'] + 1} / {len(S)}", "",
                                 ("DRAG A BOX OVER THE SHIRT OF:", ui.GREEN, .55), (label, ui.WHITE, .75),
                                 (f"boxes so far in this group: {n}", ui.YELLOW if n == 0 else ui.GREEN, .55), "",
                                 ("Use 3-6 different players per outfield group. Zoom in (wheel) on small players.", ui.GREY, .5)])
        done = {}
        for s in st["samples"]:
            done[(s["team"] or "referee", s["role"])] = done.get((s["team"] or "referee", s["role"]), 0) + 1
        y += 6
        for (tm, rl), cnt in done.items():
            c = np.mean([x["bgr"] for x in st["samples"] if (x["team"] or "referee") == tm and x["role"] == rl], axis=0)
            cv2.rectangle(panel, (12, y - 14), (34, y + 4), tuple(int(v) for v in c), -1)
            ui.text(panel, f"{tm} {rl}: {cnt}", (42, y), 0.5, outline=False)
            y += 24
        ui.put_lines(panel, [("Enter next   s skip   u undo   q finish", ui.GREY, .5), ("wheel zoom  right-drag pan  0 reset", ui.GREY, .5)],
                     panel.shape[0] - 70)
        win.show(view, panel)
        k = cv2.waitKey(30) & 0xFF
        if win.zoom_key(k):
            continue
        if k in (13, ord("n"), ord("s")):
            if k == ord("s"):
                st["samples"] = [s for s in st["samples"] if s["step"] != st["i"]]
            st["i"] += 1
        elif k == ord("u") and st["samples"]:
            st["i"] = st["samples"].pop()["step"]
        elif k == ord("q"):
            break
    win.close()

    for t in TEAM_NAMES:
        if not any(s["team"] == t and s["role"] == "outfield" for s in st["samples"]):
            raise SystemExit(f"No outfield boxes for {t}. Nothing saved - run again.")

    samples = [dict(team=s["team"], role=s["role"], bgr=[round(v, 1) for v in s["bgr"]]) for s in st["samples"]]
    KITS_JSON.write_text(json.dumps({"teams": TEAM_NAMES, "samples": samples}, indent=1), encoding="utf-8")

    groups = {}
    for s in samples:
        groups.setdefault((s["team"] or "referee", s["role"]), []).append(s["bgr"])
    sw = np.full((len(groups) * 40 + 10, 520, 3), 30, np.uint8)
    for j, ((tm, role), cols) in enumerate(groups.items()):
        c = np.median(cols, axis=0).astype(np.uint8).tolist()
        cv2.rectangle(sw, (8, 8 + j * 40), (60, 40 + j * 40), c, -1)
        cv2.putText(sw, f"{tm} {role}  ({len(cols)} boxes)  BGR {c}", (72, 30 + j * 40), 0, .55, (255, 255, 255), 1)
        print(f"{tm:10s} {role:8s} {len(cols)} boxes  BGR {c}")
    cv2.imwrite(str(OUT / "kits_check.png"), sw)
    print(f"saved -> {KITS_JSON}   (swatches: {OUT / 'kits_check.png'})\n"
          "Next: run tracking (step 3), or  python step1b_assign_teams.py  if step 1 already ran")


if __name__ == "__main__":
    main()
