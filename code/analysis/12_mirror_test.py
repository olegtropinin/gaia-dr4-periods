"""Mirror of 07: held-out asteroids where ours and ESA's periods differ and the LCDB supports exactly one side.
Same objective and minimiser at both periods. Usage (cwd = work directory): python 12_mirror_test.py <out.csv> <processes>"""
import importlib.util, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, calibrate2 as c
from multiprocessing import Pool
sp = importlib.util.spec_from_file_location("obj07", os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_esa_objective.py")); obj07 = importlib.util.module_from_spec(sp); sys.modules["obj07"] = obj07; sp.loader.exec_module(obj07)
def run(j): return obj07.fit(j)
if __name__ == "__main__":
    a = pd.read_csv("catalog_v4.csv").set_index("number"); a["E"] = a.esa_dr4_period_h.abs(); a["lc"] = pd.Series(c.load_lcdb()).reindex(a.index); eq = lambda x, y: (x / y - 1).abs() < .03
    T = a[a.lc.notna() & a.E.notna() & pd.Series([c.is_test(int(n)) for n in a.index], a.index)]; T = T[~eq(T.period_h, T.E)]; o, e = eq(T.period_h, T.lc), eq(T.E, T.lc)
    side = {**{n: "ESA" for n in T.index[e & ~o]}, **{n: "ours" for n in T.index[o & ~e]}}
    J = [(n, j, (a.period_h[n], a.E[n])) for n, j in obj07.make2([int(n) for n in side])]
    with Pool(int(sys.argv[2])) as p: R = p.map(run, J, chunksize=2)
    t = pd.DataFrame([(n, side[n], a.tier[n], u[0] ** .5, v[0] ** .5) for n, k, x, (u, v) in R], columns="number lcdb_supports tier rho_ours rho_esa".split()); t.round(5).to_csv(sys.argv[1], index=False)
    for s in ("ESA", "ours"):
        d = t[t.lcdb_supports == s]; print("LCDB supports", s, len(d), "| objective prefers ours >2%", (d.rho_ours < .98 * d.rho_esa).sum(), "| ESA >2%", (d.rho_esa < .98 * d.rho_ours).sum(), "| >10%", (d.rho_ours < .9 * d.rho_esa).sum(), (d.rho_esa < .9 * d.rho_ours).sum())
