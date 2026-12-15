"""Step 0: click pitch landmarks on a video frame -> data/calibration.json  (run once per camera angle / match)

1) A frame picker opens first: choose a CLEAR frame with many pitch lines visible.   (or:  --frame 450   /   --image my.png)
2) Then click the landmark named in the side panel; the mini pitch shows exactly where it is on the pitch.
   The frame fills your screen; mouse wheel = zoom, right-drag = pan, 0 = reset zoom - zoom in to click small points precisely.
Keys:  click = mark | s = skip (not visible) | u = undo | q or Enter = finish (needs >= 4 points, 8-12 spread out is best)
"""
import json
import sys

import cv2
import numpy as np

import ui
import viz
from config import *

L, W = PITCH_L, PITCH_W
LANDMARKS = [
    ("corner top-left", (0, 0)), ("corner top-right", (L, 0)),
    ("corner bottom-right", (L, W)), ("corner bottom-left", (0, W)),
    ("halfway line x touchline TOP", (L / 2, 0)), ("halfway line x touchline BOTTOM", (L / 2, W)),
    ("centre spot", (L / 2, W / 2)),
    ("LEFT box: goal line x top edge", (0, 18)), ("LEFT box: top-front corner", (18, 18)),
    ("LEFT box: bottom-front corner", (18, 62)), ("LEFT box: goal line x bottom edge", (0, 62)),
    ("LEFT 6-yard: top-front corner", (6, 30)), ("LEFT 6-yard: bottom-front corner", (6, 50)),
    ("LEFT penalty spot", (12, 40)),
    ("RIGHT box: goal line x top edge", (L, 18)), ("RIGHT box: top-front corner", (L - 18, 18)),
    ("RIGHT box: bottom-front corner", (L - 18, 62)), ("RIGHT box: goal line x bottom edge", (L, 62)),
    ("RIGHT 6-yard: top-front corner", (L - 6, 30)), ("RIGHT 6-yard: bottom-front corner", (L - 6, 50)),
    ("RIGHT penalty spot", (L - 12, 40)),
]


def read_frame(cap, n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    return fr if ok else None


def pick_frame():
    """Frame scrubber on the same screen-fitting window. Returns (frame, frame_number)."""
    cap = cv2.VideoCapture(str(VIDEO))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = read_frame(cap, 0)
    if total <= 0 or first is None:
        raise SystemExit(f"Cannot read video: {VIDEO}")
    win = ui.Window("pick frame", first.shape[1], first.shape[0])
    st = {"n": 0}
    cv2.createTrackbar("frame", "pick frame", 0, total - 1, lambda v: st.update(n=v))
    while True:
        fr = read_frame(cap, st["n"])
        fr = first if fr is None else fr
        view, panel = win.render(fr), win.new_panel()
        ui.put_lines(panel, [("CHOOSE A FRAME", ui.YELLOW, .75), f"frame {st['n']} / {total - 1}", "",
                             ("Pick a CLEAR frame:", ui.GREEN, .6), "- many pitch lines visible", "- sharp (no motion blur)",
                             "- not a close-up", "", ("Keys", ui.YELLOW, .6), "a / d     -1 / +1 frame", "j / l     -30 / +30 frames",
                             "slider    jump anywhere", "Enter     use this frame"])
        win.show(view, panel)
        k = cv2.waitKey(30) & 0xFF
        step = {ord("a"): -1, ord("d"): 1, ord("j"): -30, ord("l"): 30}.get(k)
        if step:
            st["n"] = int(np.clip(st["n"] + step, 0, total - 1)); cv2.setTrackbarPos("frame", "pick frame", st["n"])
        elif k in (13, ord("q")):
            break
    chosen = read_frame(cap, st["n"]); cap.release(); win.close()
    print(f"using frame {st['n']}")
    return (first if chosen is None else chosen), st["n"]


def get_frame():
    if "--image" in sys.argv:
        img = cv2.imread(sys.argv[sys.argv.index("--image") + 1])
        if img is None:
            raise SystemExit("Cannot read that image.")
        print("note: an image has no frame number - assuming frame 0. If the camera moves, use the frame picker instead.")
        return img, 0
    if "--frame" in sys.argv:
        n = int(sys.argv[sys.argv.index("--frame") + 1])
        cap = cv2.VideoCapture(str(VIDEO)); fr = read_frame(cap, n); cap.release()
        if fr is None:
            raise SystemExit("That frame number is outside the video.")
        return fr, n
    return pick_frame()


def mini_pitch(width, status, current):
    """Schematic pitch: where the landmark to click is (red), clicked (green), skipped (grey), still to do (white)."""
    img, P = viz.pitch_template(width, int(width * 0.64), pad=0.05)
    for i, (_, (x, y)) in enumerate(LANDMARKS):
        c = {"done": (0, 200, 0), "skip": (140, 140, 140)}.get(status.get(i), (255, 255, 255))
        cv2.circle(img, P(x, y), 4, c, -1, cv2.LINE_AA)
    if current is not None:
        x, y = LANDMARKS[current][1]
        cv2.circle(img, P(x, y), 11, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(img, P(x, y), 5, (0, 0, 255), -1, cv2.LINE_AA)
    return img


def main():
    frame, fno = get_frame()
    cv2.imwrite(str(OUT / "calib_frame.png"), frame)
    win = ui.Window("calibrate pitch", frame.shape[1], frame.shape[0])
    st = {"i": 0, "pts": [], "click": None, "status": {}}
    win.handler = lambda ev, x, y: st.update(click=(x, y)) if ev == "down" else None

    while st["i"] < len(LANDMARKS):
        name, _ = LANDMARKS[st["i"]]
        view, panel = win.render(frame), win.new_panel()
        for n, ((fx, fy), _) in enumerate(st["pts"], 1):
            vx, vy = win.to_view(fx, fy)
            if 0 <= vx < win.vw and 0 <= vy < win.vh:
                cv2.circle(view, (vx, vy), 7, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(view, (vx, vy), 2, (0, 255, 255), -1, cv2.LINE_AA)
                ui.text(view, str(n), (vx + 9, vy - 7), 0.55, ui.YELLOW)
        y = ui.put_lines(panel, [("CALIBRATE PITCH", ui.YELLOW, .75), f"landmark {st['i'] + 1} / {len(LANDMARKS)}", ""])
        y = ui.put_lines(panel, [("CLICK:", ui.GREEN, .6)], y)
        y = ui.put_lines(panel, [(name, ui.WHITE, .7)], y)
        mp = mini_pitch(win.pw - 24, st["status"], st["i"])
        rows = max(0, min(mp.shape[0], panel.shape[0] - (y + 4) - 150))     # keep room for the text below
        if rows:
            panel[y + 4:y + 4 + rows, 12:12 + mp.shape[1]] = mp[:rows]
        y += rows + 24
        ui.put_lines(panel, [(f"marked: {len(st['pts'])}   (need >= 4, 8-12 is best)", ui.YELLOW if len(st['pts']) < 4 else ui.GREEN, .5), "",
                             ("wheel = zoom   right-drag = pan", ui.GREY, .5), ("s skip   u undo   0 reset zoom   q finish", ui.GREY, .5)], y)
        win.show(view, panel)
        k = cv2.waitKey(30) & 0xFF
        if st["click"]:
            st["pts"].append((st["click"], LANDMARKS[st["i"]])); st["status"][st["i"]] = "done"; st["click"] = None; st["i"] += 1
        elif win.zoom_key(k):
            pass
        elif k == ord("s"):
            st["status"][st["i"]] = "skip"; st["i"] += 1
        elif k == ord("u") and st["pts"]:
            _, (n, _) = st["pts"].pop()
            st["i"] = [x[0] for x in LANDMARKS].index(n); st["status"].pop(st["i"], None)
        elif k in (ord("q"), 13):
            break
    win.close()

    if len(st["pts"]) < 4:
        raise SystemExit("Need at least 4 points. Nothing saved.")
    pix = [[float(v) for v in p] for p, _ in st["pts"]]
    pit = [[float(v) for v in q] for _, (_, q) in st["pts"]]
    H, _ = cv2.findHomography(np.float32(pix), np.float32(pit), cv2.RANSAC if len(pix) > 4 else 0, 3.0)
    if H is None:
        raise SystemExit("Could not compute the calibration: the points are too close together or on one straight line. "
                         "Nothing saved - run again and spread the landmarks over the whole pitch.")

    proj = cv2.perspectiveTransform(np.float32(pix).reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - np.float32(pit), axis=1)
    for (_, (n, _)), e in zip(st["pts"], err):
        print(f"  {n:40s} error {e:5.2f}{'   <-- check this click' if e > 4 else ''}")
    print(f"mean error {err.mean():.2f} pitch units")

    CALIB.write_text(json.dumps({"pixel_pts": pix, "pitch_pts": pit, "frame": int(fno)}, indent=1), encoding="utf-8")
    print(f"saved -> {CALIB}")

    Hi = np.linalg.inv(H)
    out = frame.copy()
    for a, b in [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0)), ((L / 2, 0), (L / 2, W)),
                 ((0, 18), (18, 18)), ((18, 18), (18, 62)), ((18, 62), (0, 62)),
                 ((L, 18), (L - 18, 18)), ((L - 18, 18), (L - 18, 62)), ((L - 18, 62), (L, 62))]:
        p = cv2.perspectiveTransform(np.float32([[a, b]]), Hi)[0].astype(int)
        cv2.line(out, tuple(p[0]), tuple(p[1]), (0, 255, 0), 3)
    cv2.imwrite(str(OUT / "calibration_check.png"), out)
    print(f"overlay saved -> {OUT / 'calibration_check.png'}  (green lines must sit on the real pitch lines)")


if __name__ == "__main__":
    main()
