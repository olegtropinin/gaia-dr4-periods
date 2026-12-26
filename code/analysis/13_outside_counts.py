"""Counts of outside evidence for the conflicts, with both TESS runs. cwd = repository. Usage: python 13_outside_counts.py

Every asteroid counts once. A source counts whichever period it supports. "TEST" = held-out half of the LCDB split."""
import pandas as pd
c = pd.read_csv("data/conflicts_with_esa.csv").set_index("number"); eq = lambda a, b: (a / b - 1).abs() <= .03
lc = c.lcdb_period_h.notna(); test = pd.Series([(2654435761 * int(n)) % 1000 < 500 for n in c.index], c.index); dh = c.durech2026_period_h.notna()
t = pd.read_csv("literature/data/conflicts_in_independent_tables.csv"); tab = c.index.isin(t.number[~t.table.str.contains("Euclid")])
d = pd.read_csv("tables/tess_check.csv").set_index("number"); d = d[d.role == "conflict"]; o = pd.read_csv("code/tess/frozen/candidates_tess.csv").set_index("number"); o = o[o.index.isin(c.index)]
ours, esa = eq(o.p_tess, c.period_h.reindex(o.index)), eq(o.p_tess, c.esa_period_h.abs().reindex(o.index)); six = o.index.difference(d.index)
print("October conflicts", len(o), "ours", ours.sum(), "ESA", esa.sum(), "| not repeated:", list(six))
print("both runs", len(d) + len(six), "ours", d.ours_ok.sum() + ours[six].sum(), "ESA", d.esa_ok.sum() + esa[six].sum())
free = tab | c.index.isin(d.index) | c.index.isin(six)
print("LCDB of either half counted: no Gaia-free period", (~free & ~lc).sum(), "| no outside period", (~free & ~lc & ~dh).sum())
print("only LCDB TEST counted:      no Gaia-free period", (~free & ~(lc & test)).sum(), "| no outside period", (~free & ~(lc & test) & ~dh).sum())
