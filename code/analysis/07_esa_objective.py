"""Residual of the ESA objective at two periods (ours and ESA's), for all conflicts and a random control sample.

Objective as in the DR4 method paper: Lommel-Seeliger triaxial ellipsoid (Muinonen & Lumme 2015), linear phase slope,
magnitude residuals weighted by 1/error (their Eq. 8), errors < 0.05 mag, no outlier rejection.
The slope is bounded to 0.02-0.06 mag/deg, the range ESA accepts, and the frequency window is +-1.5/T at both periods.
Usage (cwd = work directory): python 07_esa_objective.py <out.csv> <processes>
"""
import csv, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, ell, geom, nbody
from multiprocessing import Pool
from scipy.optimize import least_squares


def halfw(P, span): return 1.5 / span          # same frequency window at both periods


def LS(So,Eo,ba,ca):
    iC=np.array([1,1/ba**2,1/ca**2]); s=np.sqrt((So**2)@iC); e=np.sqrt((Eo**2)@iC); ca_=np.clip((So*Eo)@iC/(s*e),-1,1); a=np.arccos(ca_)
    S=np.sqrt(np.maximum(s*s+e*e+2*s*e*ca_,1e-12)); l=np.arctan2(e*np.sin(a),s+e*ca_); l=np.clip(l,1e-6,None); am=np.maximum(a-l,1e-6)
    return s*e/S*(np.cos(l-a)+np.cos(l)-np.sin(l)*np.sin(am)*np.log(1/np.tan(l/2)/np.tan(am/2)))*ba*ca
def mags(p,t,sv,ov,al):
    P_f,lam,bet,ba,ca,k,ph=p; z=np.array([np.cos(bet)*np.cos(lam),np.cos(bet)*np.sin(lam),np.sin(bet)]); u=np.array([-np.sin(lam),np.cos(lam),0]); v=np.cross(z,u)
    th=2*np.pi*P_f*t+ph; c,s=np.cos(th),np.sin(th)
    def rot(w): x,y=w@u,w@v; return np.column_stack([c*x+s*y,-s*x+c*y,w@z])
    return -2.5*np.log10(np.maximum(LS(rot(sv),rot(ov),ba,ca),1e-9))+k*al
def fit(args):
    n,(mag,rel,r,d,al,t,sv,ov),Ps=args; err=1.0857*rel; k=err<.05; y=(mag-5*np.log10(r*d))[k]; w=1/err[k]; t=t[k]-t[k].min(); sv,ov,al=sv[k],ov[k],al[k]; span=t.max(); out=[]
    bis=sv+ov; bis/=np.linalg.norm(bis,axis=1)[:,None]; q=dict(t=t,F2=10**(-.8*(y-.035*al-np.median(y-.035*al))),w=1/np.hypot(err[k],.03),a=(al-al.mean())/10,e=bis); q['w']=q['w']/np.sqrt(q['F2'])
    sw=np.sqrt(w/w.sum())
    for P in Ps:
        f0=24/P; st=1/(24*span); h=halfw(P,span); nf=int(2*h/st)+1; g=ell.grid_chi2(q,ell.FINE,f0-h,st,nf); best=(9,)
        order=np.dstack(np.unravel_index(np.argsort(g,axis=None),g.shape))[0]; used=[]
        for a,b in order:
            if any(ell.FINE[a]@ell.FINE[x]>.8 and abs(b-yy)<5 for x,yy in used): continue
            used.append((a,b)); p=ell.FINE[a]; f=f0-h+b*st; lam,bet=np.arctan2(p[1],p[0]),np.arcsin(p[2]); 
            for ba in(.6,.85):
                tr=[]
                for ph in np.arange(0,np.pi,np.pi/6):
                    m=mags((f,lam,bet,ba,ba*.9,.035,ph),t,sv,ov,al); e=y-m; e=e-np.sum(e*sw**2); tr.append((np.sum((e*sw)**2),ph))
                ph=min(tr)[1]
                def F(x):
                    m=mags((f+x[0]*st,lam+x[1],x[2],x[3],x[3]*x[4],x[5],x[6]),t,sv,ov,al); e=y-m; return (e-np.sum(e*sw**2))*sw
                try: o=least_squares(F,[0,0,np.clip(bet,-1.5,1.5),ba,.9,.035,ph],bounds=([-60,-4,-1.57,.15,.15,.02,-4],[60,4,1.57,1,1,.06,8]),x_scale=[1,.2,.2,.1,.1,.01,.2],max_nfev=40)
                except Exception: continue
                if 2*o.cost<best[0]: best=(2*o.cost,24/(f+o.x[0]*st),*o.x[1:])
            if len(used)>=6: break
        out.append(best)
    return n,int(k.sum()),int((~k).sum()),out
def make2(nums):
    T=dict(np.load('data/transits.npz')); els=geom.load_elements(); P=nbody.Planets(); ix={int(n):k for k,n in enumerate(T['nums'])}; J=[]; by={}
    for n in nums: by.setdefault(els[n][0],[]).append(n)
    ce,se=np.cos(ell.EPS),np.sin(ell.EPS); ec=lambda b:np.column_stack([b[:,0],b[:,1]*ce+b[:,2]*se,-b[:,1]*se+b[:,2]*ce])
    for ep,kk in by.items():
        gt,gr=nbody.integrate(np.array([els[n][1:] for n in kk]),ep,T['epoch'].min()-6,T['epoch'].max()+6,P)
        for j,n in enumerate(kk):
            k=ix[n]; s=slice(T['start'][k],T['start'][k]+T['count'][k]); jd=T['epoch'][s]; gb=np.column_stack([T[x][s] for x in('gx','gy','gz')]); t=jd.copy()
            for _ in range(3): a=nbody.interp_positions(gt,gr,j,t).astype(float); d=np.linalg.norm(a-gb,axis=1); t=jd-d*ell.LT
            rh=a-P.pos('10',t).T; r=np.linalg.norm(rh,axis=1); sv=-rh/r[:,None]; ov=(gb-a)/d[:,None]; al=np.degrees(np.arccos(np.clip(np.sum(sv*ov,1),-1,1)))
            J.append((n,(T['mag'][s].astype(float),T['rel_err'][s].astype(float),r,d,al,t,ec(sv),ec(ov))))
    return J


if __name__ == "__main__":
    a = pd.read_csv("catalog_v4.csv").set_index("number"); a["E"] = a.esa_dr4_period_h.abs(); A = a[(a.tier == "A") & a.E.notna()]; agree = (A.period_h / A.E - 1).abs() < .03
    C = sorted(A.index[~agree]); K = sorted(int(x) for x in np.random.default_rng(1).choice(sorted(A.index[agree]), 600, replace=False)); role = {**{n: "conflict" for n in C}, **{n: "control" for n in K}}
    out = sys.argv[1]; done = {int(r["number"]) for r in csv.DictReader(open(out))} if os.path.exists(out) else set(); todo = [int(n) for n in np.random.default_rng(2).permutation(C + K) if n not in done]
    J = [(n, j, (a.period_h[n], a.E[n])) for n, j in make2(todo)]; new = not done; f = open(out, "a", newline=""); w = csv.writer(f)
    if new: w.writerow("number role n_used period_h esa_period_h rho_ours rho_esa ba_ours ca_ours slope_ours ba_esa slope_esa".split())
    with Pool(int(sys.argv[2])) as p:
        for i, (n, k, x, o) in enumerate(p.imap_unordered(fit, J, chunksize=2)):
            u, v = o; w.writerow([n, role[n], k, a.period_h[n], a.E[n]] + ([f"{z:.5f}" for z in (u[0] ** .5, v[0] ** .5, u[4], u[4] * u[5], u[6], v[4], v[6])] if len(u) > 1 and len(v) > 1 else [""] * 7))
            if i % 100 == 99: f.flush(); print(i + 1, len(J), flush=True)
