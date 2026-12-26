"""List of the high-confidence (tier A) periods with their group. Usage (cwd = repository): python code/analysis/14_high_confidence_list.py"""
import pandas as pd
a = pd.read_csv("data/gaia_dr4_periods.csv", dtype=str, keep_default_na=False); a = a[a.tier == "A"].copy()
new, conf = (set(pd.read_csv(f"data/{f}.csv", dtype=str).number) for f in ("candidates_new", "conflicts_with_esa"))
g = ["differs_from_dr4" if n in conf else "agrees_with_dr4" if e else "new_candidate" if n in new else "not_in_dr4_published_elsewhere" for n, e in zip(a.number, a.esa_period_h)]
a.insert(1, "group", g); a.drop(columns="tier").to_csv("data/high_confidence_periods.csv", index=False); print(len(a), a.group.value_counts().to_dict())
