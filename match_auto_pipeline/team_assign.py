"""Team assignment from kit colours. Separate from step1 so it can be re-run in seconds
(python step1b_assign_teams.py) after changing kits.json (step0b), KIT_MAX_DIST, FIRST_TEAM_ATTACKS_RIGHT ..."""
import json
import sys
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from config import *


def safe_save(df, path):
    """Write to a temp file, then swap it in; if the target is locked keep it under *_new instead."""
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    for _ in range(5):
        try:
            tmp.replace(path)
            return path
        except OSError:
            time.sleep(1.0)
    alt = path.with_name(path.stem + "_new" + path.suffix)
    tmp.replace(alt)
    print(f"\n!! {path.name} is locked (close it in Excel/preview, pause OneDrive). "
          f"Saved as {alt.name} - rename it to {path.name} when the lock is gone.")
    return alt


def load_picks():
    """Hand-picked kit colours from step0b (None if absent or made for a different match)."""
    if not KITS_JSON.exists():
        return None
    k = json.loads(KITS_JSON.read_text(encoding="utf-8"))
    if k.get("teams") != TEAM_NAMES:
        print(f"note: {KITS_JSON.name} was made for {k.get('teams')}, not {TEAM_NAMES} - ignoring it.")
        return None
    return k["samples"]


def assign_from_picks(med, samples):
    """Nearest hand-picked colour class (team/role) wins; too far from every class -> 'other'."""
    cls = {}
    for s in samples:
        cls.setdefault((s["team"], s["role"]), []).append(s["bgr"])
    centres = {k: np.median(v, axis=0) for k, v in cls.items()}
    team, counts = {}, {}
    for t, c in med.items():
        d = {k: np.linalg.norm(np.array(c, float) - ctr) for k, ctr in centres.items()}
        k = min(d, key=d.get)
        ok = d[k] <= PICK_MAX_DIST and k[0] is not None            # referee class -> 'other'
        team[t] = k[0] if ok else "other"
        counts[k if ok else ("other", "")] = counts.get(k if ok else ("other", ""), 0) + 1
    for (tm, role), n in sorted(counts.items(), key=lambda kv: str(kv[0])):
        print(f"  picked colours: {n:3d} tracks -> {tm} {role}")
    return team


def cluster_assign(med):
    """Fallback without picks: cluster colours; KIT_COLORS only chooses which big cluster is each team."""
    missing = [t for t in TEAM_NAMES if t not in KIT_COLORS]
    if missing:
        sys.exit("No kit colours known. Run  python step0b_pick_kits.py  (click-pick them), or set KIT_COLORS "
                 f"in config.py for {missing} (options: {', '.join(PALETTE)}).")
    kits = {t: np.array(kit_bgr(KIT_COLORS[t]), float) for t in TEAM_NAMES}
    tids = list(med)
    X = np.array([med[t] for t in tids], float)
    k = min(6, len(tids))
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    ctr, sizes = km.cluster_centers_, np.bincount(km.labels_, minlength=k)
    big = [c for c in range(k) if sizes[c] >= max(4, 0.08 * len(tids))]
    if len(big) < 2:
        big = list(np.argsort(sizes)[::-1][:2])
    a, b = TEAM_NAMES
    da = np.linalg.norm(ctr - kits[a], axis=1)
    db = np.linalg.norm(ctr - kits[b], axis=1)
    ca, cb = min(((x, y) for x in big for y in big if x != y), key=lambda p: da[p[0]] + db[p[1]])
    anchor = {a: ctr[ca], b: ctr[cb]}
    cl = {}
    for c in range(k):
        d = {t: np.linalg.norm(ctr[c] - anchor[t]) for t in TEAM_NAMES}
        t = min(d, key=d.get)
        cl[c] = t if d[t] <= KIT_MAX_DIST else "other"
        print(f"  colour cluster {c}: {sizes[c]:3d} tracks, BGR {ctr[c].round(0).astype(int).tolist()} -> {cl[c]}")
    return {t: cl[l] for t, l in zip(tids, km.labels_)}


def assign_teams(med, df):
    """med: {track_id: median torso colour (BGR)}  ->  {track_id: team name or 'other'}"""
    picks = load_picks()
    team = assign_from_picks(med, picks) if picks else cluster_assign(med)

    # keeper safety net by position: 'other' in a goal zone, or any track that stays put in a goal zone
    g = df[df.entity_type.isin(PLAYER_TYPES)].groupby("track_id").agg(
        x=("x", "median"), y=("y", "median"), sx=("x", "std"), n=("x", "size"))
    defends_left = [t for t in TEAM_NAMES if ATTACK_RIGHT[t]][0]        # attacks right = defends x = 0
    defends_right = [t for t in TEAM_NAMES if not ATTACK_RIGHT[t]][0]
    for t in list(team):
        if t not in g.index:
            continue
        r = g.loc[t]
        for gx, defender in ((0.0, defends_left), (PITCH_L, defends_right)):
            in_zone = abs(r.x - gx) <= KEEPER_ZONE and 20 <= r.y <= PITCH_W - 20
            if team[t] == "other" and r.n >= 15 and in_zone and not picks:
                team[t] = defender
            elif in_zone and r.n >= 20 and (r.sx if r.sx == r.sx else 0) <= KEEPER_STILL:
                team[t] = defender
    # classes from the detector: referee -> never a team player; goalkeeper -> the team defending the goal he stands at
    for t, grp in df[df.entity_type.isin(["referee", "goalkeeper"]) & (df.track_id >= 0)].groupby("track_id"):
        if grp.entity_type.mode().iloc[0] == "referee":
            team[int(t)] = "other"
        else:
            team[int(t)] = defends_left if grp.x.median() < PITCH_L / 2 else defends_right
    return team


def save_team_check(thumbs, team):
    """Contact sheet of sample crops per assigned group, labelled with track id -> outputs/team_check.png"""
    rows = []
    for g in TEAM_NAMES + ["other"]:
        ids = [t for t, v in team.items() if v == g and thumbs.get(t)][:20]
        strip = np.full((118, 20 * 40, 3), 40, np.uint8)
        cv2.putText(strip, f"{g}  ({sum(v == g for v in team.values())} tracks)", (4, 14), 0, .55, (0, 255, 255), 1)
        for i, t in enumerate(ids):
            strip[20:92, i * 40:i * 40 + 36] = thumbs[t][0]
            cv2.putText(strip, str(t), (i * 40 + 2, 108), 0, .4, (255, 255, 255), 1)
        rows.append(strip)
    cv2.imwrite(str(OUT / "team_check.png"), np.vstack(rows))
