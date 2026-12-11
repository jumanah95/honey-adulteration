"""Pilot (Item 3): can a training revision help before the full rerun? Inner validation ONLY.

Seed 0, all 7 outer folds x 6 inner folds, 50 epochs. Records inner-validation curves for:
  * unweighted M1, lambda in {0.1, 0.5, 1.0}       (M0 unweighted = saved curves_m0.csv, seed 0)
  * class-weighted M0 (= M1 with lambda 0) and class-weighted M1, lambda in {0.1, 0.5, 1.0}
Class weights are "balanced": w_c = N / (2 * N_c), computed on each training set.
No held-out product (dev_eval) and no acquisition 6 is used. Candidate rules (plain vs smoothed
checkpoint selection, unweighted vs class-weighted) are compared afterwards on these curves only.

Each (setting, outer fold) is saved as soon as it finishes, so a lost Colab session can resume.
  from google.colab import drive; drive.mount('/content/drive')
  !python pilot_m1.py --data adulteration_dataset_26_08_2021.csv --out /content/drive/MyDrive/honey_pilot
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.splits import load, make_splits, KEEP
from train_m0 import standardize
from train_m1 import M1Backend

SEED, EPOCHS = 0, 50
SETTINGS = [("unweighted", [0.1, 0.5, 1.0]), ("weighted", [0.0, 0.1, 0.5, 1.0])]


def balanced_weights(y):
    n = np.bincount(y, minlength=2)
    return (len(y) / (2 * n)).tolist()


def main(a):
    os.makedirs(a.out, exist_ok=True); backend = M1Backend()
    df = load(a.data); s = make_splits(df)
    bands = [c for c in df.columns if c.endswith("nm")]; dfi = df.set_index("row_id")
    X_all = dfi[bands].values.astype(np.float32); y_all = dfi["label"].values
    c_all = dfi["Concentration_Class"].values; r_all = (dfi["Concentration"].values / 100).astype(np.float32)
    pos = pd.Series(np.arange(len(dfi)), index=dfi.index)
    idx = {k: pos[g.row_id].values for k, g in s.groupby(["outer_fold", "inner_fold", "role"])}
    acq = dfi["Acquisition"].values
    assert all((acq[idx[k]] <= 5).all() for k in idx if k[2] in ("inner_train", "inner_val"))

    # check: M1 with lambda 0 and no weights must reproduce the saved M0 curves (first outer fold)
    if os.path.exists(a.m0_curves):
        m0 = pd.read_csv(a.m0_curves); outer = KEEP[0]; diffs = []
        for inner in [p for p in KEEP if p != outer]:
            tr, va = idx[(outer, inner, "inner_train")], idx[(outer, inner, "inner_val")]
            Xtr, Xva = standardize(X_all[tr], X_all[va])
            rows = backend.fit(backend.new_model(SEED), Xtr, y_all[tr], r_all[tr], 0.0, 5, SEED, Xva, y_all[va], c_all[va])
            ref = m0[(m0.seed == SEED) & (m0.outer_fold == outer) & (m0.inner_fold == inner)].sort_values("epoch").head(5)
            diffs.append(np.abs(np.array([r["selection_score"] for r in rows]) - ref.selection_score.values).max())
        print(f"Check: M1 with lambda 0 reproduces saved M0 curves (5 epochs, {outer}): max difference {max(diffs):.2e}",
              "-> OK" if max(diffs) < 1e-6 else "-> DIFFERENT")

    t0 = time.time()
    for setting, lams in SETTINGS:
        for outer in KEEP:
            path = f"{a.out}/pilot_{setting}_{outer}.csv"
            if os.path.exists(path):
                print(f"skip (already saved): {setting} {outer}"); continue
            rows_out = []
            for lam in lams:
                for inner in [p for p in KEEP if p != outer]:
                    tr, va = idx[(outer, inner, "inner_train")], idx[(outer, inner, "inner_val")]
                    Xtr, Xva = standardize(X_all[tr], X_all[va])
                    cw = balanced_weights(y_all[tr]) if setting == "weighted" else None
                    rows = backend.fit(backend.new_model(SEED), Xtr, y_all[tr], r_all[tr], lam, EPOCHS, SEED,
                                       Xva, y_all[va], c_all[va], class_weight=cw)
                    rows_out += [{"setting": setting, "outer_fold": outer, "lambda": lam, "inner_fold": inner, **r} for r in rows]
            pd.DataFrame(rows_out).to_csv(path, index=False)
            print(f"saved {setting:10s} {outer:16s} ({(time.time() - t0) / 60:.1f} min so far)")
    print("Pilot finished. Send the whole folder:", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="/content/drive/MyDrive/honey_pilot")
    ap.add_argument("--m0_curves", default="curves_m0.csv")
    main(ap.parse_args())
