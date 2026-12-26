"""Outside support for the conflicts, split by presence in the LCDB. cwd = repository."""
import pandas as pd
t=pd.read_csv("literature/data/conflicts_in_independent_tables.csv"); d=pd.read_csv("data/conflicts_with_esa.csv").set_index("number"); t["lc"]=d.lcdb_period_h.reindex(t.number).values; t["dh"]=d.durech2026_period_h.reindex(t.number).values
t["o"]=(t.ours_h/t.published_h-1).abs()<.03; t["e"]=(t.esa_h/t.published_h-1).abs()<.03; t=t[~t.table.str.contains("Euclid")]
for nm,m in(("all",t.lc.notna()|t.lc.isna()),("no LCDB",t.lc.isna()),("no LCDB, without McNeill",t.lc.isna()&~t.table.str.contains("McNeill")),("no LCDB, no D&H",t.lc.isna()&t.dh.isna())):
    s=t[m]; g=s.groupby("number")[["o","e"]].any(); print(nm,len(g),"ours",g.o.sum(),"ESA",g.e.sum())
s=t[t.lc.isna()]; print(s.groupby("table").agg(n=("o","size"),ours=("o","sum"),esa=("e","sum")).to_string())
import calibrate2 as c
for nm,m in(("LCDB",t.lc.notna()),("no LCDB",t.lc.isna())):
    for tag,k in(("any",t.table!=""),("no McNeill",~t.table.str.contains("McNeill")),("no McNeill/Durech",~t.table.str.contains("McNeill|Durech"))):
        g=t[m&k].groupby("number")[["o","e"]].any(); print(nm,tag,len(g),g.o.sum(),g.e.sum())
cov=set(t.number); d["dh"]=d.durech2026_period_h.notna(); octo=set(pd.read_csv(__import__("os").environ.get("DR4_REPO", ".") + "/code/tess/frozen/candidates_tess.csv").number)
u=[n for n in d.index if n not in cov and not d.dh[n] and not(d.lcdb_period_h[n]==d.lcdb_period_h[n])]; v=[n for n in d.index if n not in cov and not d.dh[n] and d.lcdb_period_h[n]==d.lcdb_period_h[n] and not c.is_test(int(n))]; print("no source",len(u),"of which in October TESS",len(octo&set(u)),"TUNE only",len(v))
