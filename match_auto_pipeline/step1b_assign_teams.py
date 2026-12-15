"""Re-run ONLY the team assignment (takes seconds, no video needed).
Use after editing KIT_COLORS / KIT_MAX_DIST / FIRST_TEAM_ATTACKS_RIGHT / KEEPER_ZONE in config.py,
then look at outputs/team_check.png."""
import numpy as np
import pandas as pd

from config import *
from team_assign import assign_teams, save_team_check, safe_save

cols = pd.read_csv(COLORS)
med = {int(r.track_id): (r.b, r.g, r.r) for r in cols[cols.n >= 10].itertuples()}
thumbs = {int(k): [v] for k, v in np.load(THUMBS).items()}
team = assign_teams(med, pd.read_csv(TRACKS))
safe_save(pd.DataFrame({"track_id": list(team), "team": list(team.values())}), TEAMS)
save_team_check(thumbs, team)
print("teams:", pd.Series(team).value_counts().to_dict(), "-> see outputs/team_check.png")
