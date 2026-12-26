import csv, glob, json, numpy as np, pyarrow as pa, pyarrow.parquet as pq, calibrate2 as c
def finite(x): return all(np.isfinite(v) for k in ("p_best", "gain", "unique", "depth", "rchi2", "amp") if k in x for v in [x[k]]) and np.all(np.isfinite(x.get("c", 0)))
def rd(p): return {x["num"]: x for f in sorted(glob.glob(p + "/*.jsonl")) for x in map(json.loads, open(f)) if "p_best" in x and finite(x)}
def esa():
    s = pa.concat_tables([pq.read_table(f, columns=["number_mp", "spin_period"]) for f in sorted(glob.glob("data/src/*.parquet"))]).to_pandas(); s = s[(s.number_mp > 0) & s.spin_period.notna()]
    return dict(zip(s.number_mp.astype(int), s.spin_period))
TB = json.load(open("report.json"))["double_harm_threshold"]
def v3p(r): return c.final_period(r, TB)
L = lambda x: np.log(max(x, 1e-9))
def feat(v4, v3, e):
    """v4 result, v3 result (or None), |ESA period| (0 = none). Returns (S features, S+E extras)."""
    p = v4["p_best"]; k = v4["c"]; near = lambda q: min(abs(L(p / q)), .5)
    f = [L(v4["gain"] - 1), L(v4["unique"] - 1), L(v4["depth"]), L(v4["n"]), v4["span"] / 1000, min(v4["amp"], 1), L(v4["rchi2"]), L(p), abs(v4["beta"]) / 90,
         float(np.clip(k[1] / (abs(k[0]) + 1e-6), -2, 2)), float(np.clip(k[2], -1, 1)), L((v4["unique"] - 1) * v4["n"])]
    if v3: q = v3p(v3); f += [float(near(q) < .003), near(q), near(2 * q), near(q / 2), L(v3["gain"] - 1), L(v3["unique"] - 1), v3["harm_ratio"] if v3["harm_ratio"] < 5 else 5, L(v3["rchi2"]), float((v3["sense"] > 0) == (v4["beta"] > 0))]
    else: f += [0, .5, .5, .5, -9, -9, 1, 0, 0]
    return f, [float(e > 0), float(e > 0 and near(e) < .003), near(e) if e else .5, near(2 * e) if e else .5, near(e / 2) if e else .5]
