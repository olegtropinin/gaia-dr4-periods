"""Lead's own recount of the numbers added in the last revision (cwd = work directory)."""
import pandas as pd, numpy as np, calibrate2 as c
R=__import__("os").environ.get("DR4_REPO", ".") + "/"; C=pd.read_csv(R+"data/conflicts_with_esa.csv").set_index("number"); t=pd.read_csv(R+"tables/tess_check.csv").set_index("number"); oc=pd.read_csv(__import__("os").environ.get("DR4_REPO", ".") + "/code/tess/frozen/candidates_tess.csv").set_index("number")
a=pd.read_csv("catalog_v4.csv").set_index("number"); lc=pd.Series(c.load_lcdb()); test=pd.Series([c.is_test(int(n)) for n in a.index],a.index)
near=lambda x,y:(x/y-1).abs()<.03
d=C.index; L=lc.reindex(d); T=test[d]; print("TEST conflicts",near(C.period_h,L)[T&L.notna()].sum(),(T&L.notna()).sum())
tess=set(t.index[t.role=="conflict"])|(set(oc.index)&set(d)); print("TESS union",len(tess)); dh=set(d[C.durech2026_period_h.notna()])
x=pd.read_csv(R+"data/gaia_dr4_periods.csv").set_index("number"); A=x[x.tier=="A"]; print("unphysical",A.unphysical_axes.sum(),len(A))
e=pd.read_csv(R+"tables/tess_eval.csv").set_index("number"); th=(e.status=="ok")&(e.dchi_alt<46.3)&(e.role=="conflict"); q=e[th]; P=np.where(q.dchi_half<.44*q.dchi,2*q.p_tess,q.p_tess); P=pd.Series(P,q.index); print("below threshold",len(q),near(P,C.period_h[q.index]).sum(),near(P,C.esa_period_h.abs()[q.index] if "esa_period_h" in C else a.esa_dr4_period_h.abs()[q.index]).sum())
n=oc.index.difference(d); a2=a.reindex(oc.index); m=a2.esa_dr4_period_h.isna()&(a2.prob_correct>=.833)&(a2.period_h<100) if "prob_correct" in a2 else None
if m is not None: print("October no ESA period",near(oc.p_tess,a2.period_h)[m].sum(),m.sum())
