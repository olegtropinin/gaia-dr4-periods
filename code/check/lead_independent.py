"""Outside support for the conflicts, split by presence in the LCDB. cwd = repository."""
import pandas as pd
t=pd.read_csv("literature/data/conflicts_in_independent_tables.csv"); d=pd.read_csv("data/conflicts_with_esa.csv").set_index("number"); t["lc"]=d.lcdb_period_h.reindex(t.number).values; t["dh"]=d.durech2026_period_h.reindex(t.number).values
t["o"]=(t.ours_h/t.published_h-1).abs()<.03; t["e"]=(t.esa_h/t.published_h-1).abs()<.03; t=t[~t.table.str.contains("Euclid")]
for nm,m in(("all",t.lc.notna()|t.lc.isna()),("no LCDB",t.lc.isna()),("no LCDB, without McNeill",t.lc.isna()&~t.table.str.contains("McNeill")),("no LCDB, no D&H",t.lc.isna()&t.dh.isna())):
    s=t[m]; g=s.groupby("number")[["o","e"]].any(); print(nm,len(g),"ours",g.o.sum(),"ESA",g.e.sum())
s=t[t.lc.isna()]; print(s.groupby("table").agg(n=("o","size"),ours=("o","sum"),esa=("e","sum")).to_string())
