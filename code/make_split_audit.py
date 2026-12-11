"""Split audit: reconstructed image IDs and the evidence that the split keeps images whole.

Image membership is not stored in the released CSV. Each image is reconstructed as a block of
25 consecutive rows with the same product, nominal level and acquisition (all 228 images of the
filtered set form such blocks, including both Manuka 10% mixtures).
  python make_split_audit.py --data adulteration_dataset_26_08_2021.csv --out results/split_audit
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.splits import load, make_splits, check

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="results/split_audit")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
df = load(a.data).sort_values("row_id")
ids, n = [], 0
for _, g in df.groupby(["product", "Concentration_Class", "Acquisition"], sort=False):
    r = g.row_id.values; blocks = np.split(r, np.where(np.diff(r) != 1)[0] + 1)
    assert all(len(b) == 25 for b in blocks), "an image is not a block of 25 consecutive rows"
    for b in blocks:
        ids += [(x, f"img{n:03d}") for x in b]; n += 1
img = pd.DataFrame(ids, columns=["row_id", "reconstructed_image_id"])
df = df.merge(img, on="row_id"); df[["row_id", "product", "Concentration_Class", "Acquisition", "reconstructed_image_id"]] \
    .to_csv(f"{a.out}/reconstructed_image_ids.csv", index=False)
base = load(a.data); s = make_splits(base); check(base, s)
s = s.merge(df[["row_id", "product", "Acquisition", "Concentration_Class", "reconstructed_image_id"]], on="row_id")
lines = [f"images reconstructed: {n} (all blocks of 25 rows)"]
for (o, i), g in s.groupby(["outer_fold", "inner_fold"]):
    per_img = g.groupby("reconstructed_image_id").role.nunique()
    assert (per_img == 1).all(), "an image is split across roles"
lines.append("every image has exactly one role in every outer and inner fold: OK")
ex = s[(s.outer_fold == "C10_MultiFloral") & (s.inner_fold.isin(["-", "C1_Clover"]))]
ex.sort_values(["inner_fold", "role", "row_id"]).to_csv(f"{a.out}/example_outer_C10_MultiFloral_inner_C1_Clover.csv", index=False)
summ = ex.groupby(["inner_fold", "role", "product", "Acquisition"]).agg(spectra=("row_id", "size"),
        images=("reconstructed_image_id", "nunique")).reset_index()
summ.to_csv(f"{a.out}/example_summary.csv", index=False)
lines.append("leakage checks in src/splits.py: passed")
open(f"{a.out}/audit_log.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
