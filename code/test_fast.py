"""chi2_grid must equal chi2_grid_slow on random and degenerate inputs."""
import numpy as np, period3 as p
g=np.random.default_rng(0); m=0
for k in range(60):
    n=int(g.integers(25,120)); t=np.sort(g.uniform(0,2000,n)); se=np.concatenate([[0],np.cumsum(np.diff(t)>60)]); b=np.hstack([np.eye(se.max()+1)[se],g.uniform(5,30,n)[:,None]])
    y=g.normal(0,.2,n); sw=1/g.uniform(.03,.1,n); off=g.uniform(0,6,n); f=np.linspace(.024,.03,700)+g.uniform(0,11)
    a,c=p.chi2_grid(t,y,sw,b,f,off=off),p.chi2_grid_slow(t,y,sw,b,f,off=off); m=max(m,np.abs(a/c-1).max())
print("max rel diff",m); assert m<1e-5
