"""Rebuilds the 21 final M1 models after the Colab session was lost.

Uses the (lambda, epoch) pairs that the full train_m1.py run selected on the inner folds
(printed in its output) and retrains only the final models (~1 minute). Training is seeded,
so the rebuilt models must reproduce the held-out results printed by the full run;
the script checks this line by line. Acquisition 6 (test) is NOT used.

  !python retrain_m1_final.py --data adulteration_dataset_26_08_2021.csv
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.splits import load, make_splits, KEEP
from src.metrics import evaluate
from train_m0 import SEEDS, standardize
from train_m1 import M1Backend

# selected (lambda, epoch) and held-out (low-level detection, false alarm), copied from the full run's output
FULL_RUN = {
    0: [(1.0, 7, 0.000, 0.000), (0.1, 9, 1.000, 0.920), (0.1, 1, 1.000, 1.000), (0.1, 9, 0.884, 0.288),
        (1.0, 6, 1.000, 0.976), (1.0, 2, 0.900, 1.000), (1.0, 2, 1.000, 0.552)],
    1: [(1.0, 8, 0.000, 0.024), (0.5, 9, 1.000, 0.984), (0.1, 1, 1.000, 1.000), (0.5, 5, 0.608, 0.000),
        (1.0, 1, 0.864, 0.960), (1.0, 1, 0.912, 1.000), (1.0, 19, 0.336, 0.120)],
    2: [(0.1, 6, 0.000, 0.032), (1.0, 7, 1.000, 0.976), (0.1, 2, 1.000, 1.000), (0.1, 7, 0.856, 0.560),
        (1.0, 7, 1.000, 0.896), (0.1, 1, 0.744, 1.000), (1.0, 5, 0.744, 0.136)],
}


def main(args):
    backend = M1Backend(); out = args.out; os.makedirs(f"{out}/models", exist_ok=True)
    df = load(args.data); s = make_splits(df)
    bands = [c for c in df.columns if c.endswith("nm")]
    dfi = df.set_index("row_id")
    X_all = dfi[bands].values.astype(np.float32); y_all = dfi["label"].values
    c_all = dfi["Concentration_Class"].values; r_all = (dfi["Concentration"].values / 100).astype(np.float32)
    pos = pd.Series(np.arange(len(dfi)), index=dfi.index)
    idx = {k: pos[g.row_id].values for k, g in s.groupby(["outer_fold", "inner_fold", "role"])}

    rows, pooled, all_match = [], [], True
    for seed in SEEDS:
        ys, ps, cs = [], [], []
        for outer, (lam, ep, exp_low, exp_fa) in zip(KEEP, FULL_RUN[seed]):
            tr, dv = idx[(outer, "-", "final_train")], idx[(outer, "-", "dev_eval")]
            Xtr, Xdv = standardize(X_all[tr], X_all[dv])
            model = backend.new_model(seed)
            backend.fit(model, Xtr, y_all[tr], r_all[tr], lam, ep, seed)
            backend.save(model, f"{out}/models/m1_seed{seed}_{outer}.pt")
            pred = backend.logits(model, Xdv).argmax(1)
            m = evaluate(y_all[dv], pred, c_all[dv])
            match = round(m["low_level_detection"], 3) == exp_low and round(m["false_alarm"], 3) == exp_fa
            all_match &= match
            rows.append({"seed": seed, "outer_fold": outer, "selected_lambda": lam, "selected_epoch": ep, **m})
            ys.append(y_all[dv]); ps.append(pred); cs.append(c_all[dv])
            print(f"seed {seed} | {outer:16s} | low-level {m['low_level_detection']:.3f} (full run {exp_low:.3f})"
                  f" | false alarm {m['false_alarm']:.3f} (full run {exp_fa:.3f}) | {'MATCH' if match else 'DIFFERENT'}")
        pooled.append({"seed": seed, **evaluate(np.concatenate(ys), np.concatenate(ps), np.concatenate(cs))})
    pd.DataFrame(rows).to_csv(f"{out}/dev_eval_by_fold.csv", index=False)
    pd.DataFrame(pooled).to_csv(f"{out}/dev_eval_pooled_by_seed.csv", index=False)
    print("\nAll 21 models reproduce the full run:", all_match)
    print(f"Models saved in {out}/models/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_m1")
    main(ap.parse_args())
