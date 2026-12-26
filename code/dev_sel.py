import numpy as np, sys; from feats import *
from sklearn.ensemble import HistGradientBoostingClassifier as H; from sklearn.linear_model import LogisticRegression as LR; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold; from sklearn.metrics import roc_auc_score
V4 = rd("v4_tune"); V3 = rd("results"); E = esa(); lc = c.load_lcdb(); N = sorted(V4); y = np.array([abs(V4[n]["p_best"] / lc[n] - 1) < .03 for n in N])
y3 = np.array([n in V3 and abs(v3p(V3[n]) / lc[n] - 1) < .03 for n in N]); ye = np.array([n in E and abs(abs(E[n]) / lc[n] - 1) < .03 for n in N]); print("TUNE", len(N), "v4 %.3f v3 %.3f ESA %.3f (missing=wrong) any %.3f" % (y.mean(), y3.mean(), ye.mean(), (y | y3 | ye).mean()))
F = [feat(V4[n], V3.get(n), abs(E.get(n, 0))) for n in N]; S = np.array([a for a, b in F]); SE = np.array([a + b for a, b in F]); cv = StratifiedKFold(5, shuffle=True, random_state=0); sh = np.array([V4[n]["p_best"] < 100 for n in N])
def show(name, p, y=y):
    o = np.argsort(-p * sh); pr = np.cumsum(y[o]) / np.arange(1, len(o) + 1); print("%-22s AUC %.3f  share of TUNE kept at precision " % (name, roc_auc_score(y, p)) + " ".join("%.0f%%:%.3f" % (100 * t, (np.where(pr >= t)[0].max() + 1) / len(o) if (pr >= t).any() else 0) for t in (.9, .92, .85)))
import csv; C = {int(r["number"]): float(r["prob_correct"]) for r in csv.DictReader(open("catalog.csv"))}; show("v3 as frozen", np.array([C.get(n, 0) for n in N]), y3)
for nm, X in (("S", S), ("S+E", SE)):
    for mn, m in (("logistic", make_pipeline(StandardScaler(), LR(max_iter=2000))), ("boosted trees", H(max_iter=200, learning_rate=.05, max_leaf_nodes=12, l2_regularization=1))): show(nm + " " + mn, cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1])
