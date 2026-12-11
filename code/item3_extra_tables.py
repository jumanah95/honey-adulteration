"""Extra Item 3 tables from saved outputs only (no training): per-seed pooled results, and per-product
differences for M2 - M1 and M1 - M1-shuffled. Held-out product, acquisitions 1-5 (dev_eval)."""
import sys, numpy as np, pandas as pd
from run_item3 import Data, KEEP
from src.metrics import evaluate
D = Data(sys.argv[1]); out = sys.argv[2]
names = {"M0": "M0", "M1": "M1", "M1-shuffled": "M1-shuffled", "M1-shuffled_matched_epoch": "M1-shuffled (matched epoch)", "M2": "M2"}
ps = []
for f, n in names.items():
    t = pd.read_csv(f"{out}/heldout_pooled_{f}.csv"); t.insert(0, "model", n); ps.append(t)
ps = pd.concat(ps); ps.to_csv(f"{out}/table_per_seed.csv", index=False)
print(ps[["model", "seed", "accuracy", "balanced_accuracy", "low_level_detection", "false_alarm"]].round(3).to_string(index=False))

r1 = pd.read_csv(f"{out}/stage1_rebuild.csv")
rows = []
for seed in (0, 1, 2):
    for outer in KEEP:
        dv = D.get(outer, "-", "dev_eval"); y, c = D.y[dv], D.c[dv]
        m = {"M1": r1[(r1.model == "M1") & (r1.seed == seed) & (r1.outer_fold == outer)].iloc[0].to_dict()}
        for k, f in (("M2", "m2"), ("M1-shuffled", "shuffled_selected")):
            m[k] = evaluate(y, np.load(f"{out}/pred_{f}_s{seed}_{outer}.npy"), c)
        for comp, a, b in (("M2 - M1", "M2", "M1"), ("M1 - M1-shuffled", "M1", "M1-shuffled")):
            rows.append({"comparison": comp, "seed": seed, "product": outer,
                         **{k: (m[a][k] - m[b][k]) * 100 for k in ("detect_5", "detect_10", "false_alarm", "balanced_accuracy")}})
pp = pd.DataFrame(rows)
pp.to_csv(f"{out}/table_per_product_diff_per_seed.csv", index=False)
mean = pp.groupby(["comparison", "product"], sort=False)[["detect_5", "detect_10", "false_alarm", "balanced_accuracy"]].mean()
mean.to_csv(f"{out}/table_per_product_diff.csv")
print(mean.round(1).to_string())
