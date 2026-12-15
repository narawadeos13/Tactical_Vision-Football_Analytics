"""Spread player identities over broken tracks - precision first (a wrong name is worse than no name).
You tag the players visible in ONE frame (step2c). The tracker breaks a player into several track IDs; a new track
inherits a player's identity only when ALL of this holds:
  - same team and never at the same time as one of that player's tracks (one player cannot be in two places at once),
  - it continues his path: his predicted position (position + running direction) matches where the new track starts/ends,
  - it fits him clearly better than every other free player (otherwise it stays unidentified).
The most certain links are made first, so one doubtful link cannot snowball into a chain of wrong names."""
import numpy as np
import pandas as pd

from config import *

MAX_GAP_S = 4.0       # longest disappearance bridged
MAX_SPEED = 10.0      # pitch units per second (~ 9 m/s, a sprint)
TOL_BASE, TOL_PER_S = 2.0, 2.0     # allowed prediction error = 2 + 2 * gap_seconds  (pitch units)
MARGIN = 2.5          # runner-up must be worse by at least this many units AND by a factor of 2
MIN_FRAMES = 8        # ignore flickers shorter than this


def _velocity(xy, fps, last):
    k = min(8, len(xy) - 1)
    if k < 2:
        return np.zeros(2)
    v = ((xy[-1] - xy[-1 - k]) if last else (xy[k] - xy[0])) * fps / k
    n = np.linalg.norm(v)
    return v if n <= MAX_SPEED else v / n * MAX_SPEED


def _info(tracks, team_of, fps):
    ppl = tracks[tracks.entity_type.isin(PLAYER_TYPES) & (tracks.track_id >= 0)].sort_values("frame")
    info = {}
    for tid, g in ppl.groupby("track_id"):
        if team_of.get(int(tid)) in TEAM_NAMES:
            xy = g[["x", "y"]].values
            info[int(tid)] = dict(team=team_of[int(tid)], s=int(g.frame.iloc[0]), e=int(g.frame.iloc[-1]), n=len(g),
                                  p0=xy[0], p1=xy[-1], v0=_velocity(xy, fps, False), v1=_velocity(xy, fps, True))
    return info


def _link_error(a, b, fps):
    """a ends before b starts. Mean of: where a should be when b starts, where b should have been when a ended."""
    gap = max((b["s"] - a["e"]) / fps, 0.0)
    return 0.5 * (np.linalg.norm(b["p0"] - (a["p1"] + a["v1"] * gap)) + np.linalg.norm(a["p1"] - (b["p0"] - b["v0"] * gap))), gap


def stitch(tracks, team_of, tagged, lineups, fps=30.0):
    """tagged: {track_id: player_id} (clicked by you). Returns ({track_id: player_id}, {track_id: 'tagged'|'stitched'})."""
    info = _info(tracks, team_of, fps)
    player_team = lineups.set_index("player_id").team.to_dict()
    assign = {t: p for t, p in tagged.items() if t in info}
    source = {t: "tagged" for t in assign}
    owned = {}
    for t, p in assign.items():
        owned.setdefault(p, []).append(t)

    def overlaps(a, b):                      # tolerate a 2-frame hand-over between two IDs
        return not (a["e"] - 2 < b["s"] or b["e"] - 2 < a["s"])

    def options(t):
        c, out = info[t], []
        for pid, mine in owned.items():
            if player_team.get(pid) != c["team"] or any(overlaps(info[o], c) for o in mine):
                continue
            before = [o for o in mine if info[o]["e"] < c["s"]]
            after = [o for o in mine if info[o]["s"] > c["e"]]
            errs, ok = [], True
            if before:                       # nearest earlier track of his
                o = max(before, key=lambda x: info[x]["e"])
                e, gap = _link_error(info[o], c, fps)
                ok &= gap <= MAX_GAP_S and e <= TOL_BASE + TOL_PER_S * gap
                errs.append(e / (TOL_BASE + TOL_PER_S * gap))
            if after:                        # nearest later track of his
                o = min(after, key=lambda x: info[x]["s"])
                e, gap = _link_error(c, info[o], fps)
                ok &= gap <= MAX_GAP_S and e <= TOL_BASE + TOL_PER_S * gap
                errs.append(e / (TOL_BASE + TOL_PER_S * gap))
            if ok and errs:
                out.append((max(errs), pid))     # normalised error: 1.0 = right at the tolerance
        return sorted(out)

    while True:                              # best-first: always make the single most certain link
        best = None
        for t in info:
            if t in assign or info[t]["n"] < MIN_FRAMES:
                continue
            opt = options(t)
            if not opt:
                continue
            if len(opt) > 1 and not (opt[1][0] >= 2 * opt[0][0] and opt[1][0] - opt[0][0] >= MARGIN / (TOL_BASE + TOL_PER_S)):
                continue                     # two players fit about equally well: do not guess
            if best is None or opt[0][0] < best[0]:
                best = (opt[0][0], t, opt[0][1])
        if best is None:
            break
        _, t, pid = best
        assign[t], source[t] = pid, "stitched"
        owned[pid].append(t)
    return assign, source


def coverage(tracks, team_of, assign):
    """Share of team-player detections that now belong to an identified player."""
    ppl = tracks[tracks.entity_type.isin(PLAYER_TYPES) & tracks.track_id.map(team_of).isin(TEAM_NAMES)]
    return float(ppl.track_id.isin(list(assign)).mean()) if len(ppl) else 0.0


def save_map(assign, source, lineups):
    info = lineups.set_index("player_id")
    rows = [dict(track_id=t, player_id=p, team=info.at[p, "team"], jersey_number=info.at[p, "jersey_number"],
                 player_name=info.at[p, "player_name"], source=source.get(t, "tagged")) for t, p in sorted(assign.items())]
    pd.DataFrame(rows, columns=["track_id", "player_id", "team", "jersey_number", "player_name", "source"]).to_csv(TRACK_MAP, index=False)
