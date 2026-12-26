"""October 2026 TESS photometry (thresholds frozen then) against the DR4 tier-A and ESA periods."""
import pandas as pd
W=""; T=__import__("os").environ.get("DR4_REPO", ".") + "/code/tess/frozen/"   # cwd = work directory
a=pd.read_csv(W+"catalog_v4.csv").set_index("number"); a["E"]=a.esa_dr4_period_h.abs(); eq=lambda x,y:(x/y-1).abs()<.03
c=pd.read_csv(T+"candidates_tess.csv").set_index("number"); a=a.join(c.p_tess,how="inner"); print("TESS detections in DR4 catalogue",len(a),"tier A",(a.tier=="A").sum())
A=a[a.tier=="A"]; print("tier A vs TESS",eq(A.period_h,A.p_tess).sum(),len(A)); k=A.E.notna()&~eq(A.period_h,A.E); X=A[k]; Y=A[A.E.notna()&~k]; Z=A[A.E.isna()]
for nm,d in(("ESA conflicts",X),("ESA confirms",Y),("no ESA",Z)): print(nm,len(d),"ours",eq(d.period_h,d.p_tess).sum(),"ESA",eq(d.E,d.p_tess).sum())
al=a[a.E.notna()&~eq(a.period_h,a.E)]; print("all solutions in conflict",len(al),eq(al.period_h,al.p_tess).sum(),eq(al.E,al.p_tess).sum()); print(X[["period_h","E","p_tess","durech2026_period_h","lcdb_period_h"]].to_string())
