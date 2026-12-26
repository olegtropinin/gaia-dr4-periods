"""Our distances and phase angles versus the ones ESA publishes, on a random sample. Usage: check_geom.py <npz> <n>"""
import sys, numpy as np, geom, nbody, period2
T=dict(np.load(sys.argv[1])); els=geom.load_elements(); P=nbody.Planets()
ok=np.where((T["count"]>=25)&np.isin(T["nums"],list(els)))[0]
miss=T["nums"][(T["count"]>=25)&~np.isin(T["nums"],list(els))]; print("targets",len(ok),"without elements",len(miss),miss[:10])
k_=np.random.default_rng(0).choice(ok,min(int(sys.argv[2]),len(ok)),replace=False)
ep=els[int(T["nums"][k_[0]])][0]; k_=[k for k in k_ if els[int(T["nums"][k])][0]==ep]
gt,gr=nbody.integrate(np.array([els[int(T["nums"][k])][1:] for k in k_]),ep,T["epoch"].min()-6,T["epoch"].max()+6,P)
da,dm,bad=[],[],[]
for j,k in enumerate(k_):
    s=slice(T["start"][k],T["start"][k]+T["count"][k]); jd=T["epoch"][s]; gb=np.column_stack([T[c][s] for c in("gx","gy","gz")]); t=jd.copy()
    for _ in range(3):
        a=nbody.interp_positions(gt,gr,j,t).astype(float); d=np.linalg.norm(a-gb,axis=1); t=jd-d*period2.LIGHT_DAY_PER_AU
    rh=a-P.pos("10",t).T; r=np.linalg.norm(rh,axis=1); al=np.degrees(np.arccos(np.clip(np.sum(-rh*(gb-a),axis=1)/(r*d),-1,1)))
    x=al-T["esa_alpha"][s]; y=T["mag"][s]-5*np.log10(r*d)-T["esa_mred"][s]; da.append(np.abs(x).max()); dm.append(np.abs(y).max())
    if da[-1]>.05: bad.append((int(T["nums"][k]),round(da[-1],3),round(dm[-1],4)))
print(len(k_),"asteroids; max |d alpha| deg pct 50/95/100",np.percentile(da,[50,95,100]),"max |d reduced mag|",np.percentile(dm,[50,95,100])); print("bad",len(bad),bad[:12])
