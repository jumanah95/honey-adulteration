"""Item 2/3: train and evaluate M1 (M0 + concentration regression head, multi-task learning).

Same protocol as train_m0.py (same split, seeds, settings and budget). Differences:
  * a regression head Linear(64 -> 1) on the 64-unit hidden layer predicts the recorded
    concentration / 100; loss = cross-entropy + lambda * MSE
  * lambda in {0.1, 0.5, 1.0} is selected together with the epoch on the inner folds:
    for each lambda, the selection score is averaged over the 6 inner folds at every epoch;
    the best (lambda, epoch) pair is taken (ties: earliest epoch, then smallest lambda)
  * the final models are saved (for M2 quantization and the final test later)
Acquisition 6 (test) is NOT used.

Run in Google Colab (upload m1_code.zip and the dataset CSV):
  !unzip -o m1_code.zip
  !pip install torchinfo onnx onnxruntime onnxscript
  !python train_m1.py --data adulteration_dataset_26_08_2021.csv --quick   # short check
  !python train_m1.py --data adulteration_dataset_26_08_2021.csv           # full run (~2 h, estimate)
"""
import argparse, json, os, platform, resource, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.splits import load, make_splits, KEEP
from src.metrics import evaluate
from train_m0 import SEEDS, EPOCHS, BATCH, LR, standardize, mean_over, TorchBackend

LAMBDAS = [0.1, 0.5, 1.0]


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except Exception:
        return platform.processor() or platform.machine()


class M1Backend(TorchBackend):
    def __init__(self):
        super().__init__()
        import torch.nn as nn
        CNN1D = self.CNN1D

        class M1(CNN1D):
            """M0 layers (created first, so they get the same initial weights as M0) + regression head."""
            def __init__(self):
                super().__init__()
                self.reg = nn.Linear(64, 1)

            def forward(self, x, with_reg=False):
                t = self.torch.tanh
                h = self.pool(t(self.conv(x.unsqueeze(1)))).flatten(1)
                h = t(self.fc(h))
                return (self.out(h), self.reg(h).squeeze(1)) if with_reg else self.out(h)

        M1.torch = self.torch
        self.M1 = M1

    def new_model(self, seed):
        self.torch.manual_seed(seed); np.random.seed(seed)
        return self.M1()

    def fit(self, model, Xtr, ytr, rtr, lam, epochs, seed, Xva=None, yva=None, cva=None, class_weight=None):
        torch = self.torch
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        ce, mse = self.nn.CrossEntropyLoss(), self.nn.MSELoss()
        ce_train = ce if class_weight is None else self.nn.CrossEntropyLoss(weight=torch.tensor(class_weight, dtype=torch.float32))
        Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
        rt = torch.tensor(rtr, dtype=torch.float32)
        g = torch.Generator().manual_seed(seed)
        rows = []
        for ep in range(1, epochs + 1):
            model.train(); perm = torch.randperm(len(yt), generator=g); tot_ce = tot_mse = 0.0
            for i in range(0, len(yt), BATCH):
                b = perm[i:i + BATCH]
                opt.zero_grad()
                logits, reg = model(Xt[b], with_reg=True)
                l_ce, l_mse = ce_train(logits, yt[b]), mse(reg, rt[b])
                (l_ce + lam * l_mse).backward(); opt.step()
                tot_ce += l_ce.item() * len(b); tot_mse += l_mse.item() * len(b)
            row = {"epoch": ep, "train_ce": tot_ce / len(yt), "train_mse": tot_mse / len(yt)}
            if Xva is not None:
                logits = self.logits(model, Xva)
                row["val_ce"] = ce(torch.tensor(logits), torch.tensor(yva, dtype=torch.long)).item()
                row.update(evaluate(yva, logits.argmax(1), cva))
            rows.append(row)
        return rows

    def n_params(self, model):
        return int(sum(p.numel() for p in model.parameters()))

    def save(self, model, path):
        self.torch.save(model.state_dict(), path)

    def detection_only(self, model):
        """Detection path only (same layers and size as M0); the regression head is not exported."""
        det = self.CNN1D()
        det.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("reg.")})
        return det.eval()


def run(args, backend):
    t_start = time.time()
    seeds, outers, epochs = (SEEDS[:1], KEEP[:2], 3) if args.quick else (SEEDS, KEEP, EPOCHS)
    out = args.out + ("_quick" if args.quick else ""); os.makedirs(f"{out}/models", exist_ok=True)

    df = load(args.data); s = make_splits(df)
    bands = [c for c in df.columns if c.endswith("nm")]; assert len(bands) == 128
    dfi = df.set_index("row_id")
    X_all = dfi[bands].values.astype(np.float32); y_all = dfi["label"].values
    c_all = dfi["Concentration_Class"].values
    r_all = (dfi["Concentration"].values / 100).astype(np.float32)          # regression target
    pos = pd.Series(np.arange(len(dfi)), index=dfi.index)
    idx = {k: pos[g.row_id].values for k, g in s.groupby(["outer_fold", "inner_fold", "role"])}
    acq = dfi["Acquisition"].values
    assert all((acq[v] <= 5).all() for k, v in idx.items() if k[2] != "final_test")
    metric_keys = list(evaluate([0, 1], [0, 1], [0, 5]).keys())

    curves, inner_rows, lam_rows, dev_rows, sel_rows, train_times = [], [], [], [], [], []
    dev_pred = {seed: ([], [], []) for seed in seeds}
    cost_model = None
    for seed in seeds:
        for outer in outers:
            inners = [p for p in KEEP if p != outer]
            per = {}                                                    # (lambda, inner) -> rows
            for lam in LAMBDAS:
                for inner in inners:
                    tr, va = idx[(outer, inner, "inner_train")], idx[(outer, inner, "inner_val")]
                    Xtr, Xva = standardize(X_all[tr], X_all[va])
                    rows = backend.fit(backend.new_model(seed), Xtr, y_all[tr], r_all[tr], lam, epochs, seed,
                                       Xva, y_all[va], c_all[va])
                    per[(lam, inner)] = rows
                    curves += [{"seed": seed, "outer_fold": outer, "lambda": lam, "inner_fold": inner, **r} for r in rows]
            # mean selection score over inner folds, per lambda and epoch
            score = np.array([np.mean([[r["selection_score"] for r in per[(lam, i)]] for i in inners], axis=0)
                              for lam in LAMBDAS])                      # shape (n_lambda, epochs)
            for li, lam in enumerate(LAMBDAS):                          # lambda sensitivity (inner validation)
                e = int(np.argmax(score[li])) + 1
                lam_rows.append({"seed": seed, "outer_fold": outer, "lambda": lam, "best_epoch": e,
                                 **mean_over([per[(lam, i)][e - 1] for i in inners], metric_keys)})
            best = max(score.max(axis=1))
            ep = min(int(np.argmax(score[l])) + 1 for l in range(len(LAMBDAS)) if score[l].max() == best)
            li = min(l for l in range(len(LAMBDAS)) if score[l].max() == best and int(np.argmax(score[l])) + 1 == ep)
            lam = LAMBDAS[li]
            sel_rows.append({"seed": seed, "outer_fold": outer, "selected_lambda": lam, "selected_epoch": ep,
                             "mean_inner_selection_score": float(best)})
            inner_rows.append({"seed": seed, "outer_fold": outer, "selected_lambda": lam, "selected_epoch": ep,
                               **mean_over([per[(lam, i)][ep - 1] for i in inners], metric_keys)})
            # final retraining on the 6 development products
            tr, dv = idx[(outer, "-", "final_train")], idx[(outer, "-", "dev_eval")]
            Xtr, Xdv = standardize(X_all[tr], X_all[dv])
            model = backend.new_model(seed); t0 = time.time()
            backend.fit(model, Xtr, y_all[tr], r_all[tr], lam, ep, seed)
            train_times.append(time.time() - t0)
            backend.save(model, f"{out}/models/m1_seed{seed}_{outer}.pt")
            pred = backend.logits(model, Xdv).argmax(1)
            dev_rows.append({"seed": seed, "outer_fold": outer, "selected_lambda": lam, "selected_epoch": ep,
                             **evaluate(y_all[dv], pred, c_all[dv])})
            for lst, v in zip(dev_pred[seed], (y_all[dv], pred, c_all[dv])):
                lst.append(v)
            if cost_model is None:
                cost_model = model
            print(f"seed {seed} | held-out {outer:16s} | lambda {lam} | epoch {ep:2d} | inner score {best:.3f}"
                  f" | dev: low-level {dev_rows[-1]['low_level_detection']:.3f}, false alarm {dev_rows[-1]['false_alarm']:.3f}")

    curves = pd.DataFrame(curves); curves.to_csv(f"{out}/curves_m1.csv", index=False)
    inner_df, dev_df, lam_df = pd.DataFrame(inner_rows), pd.DataFrame(dev_rows), pd.DataFrame(lam_rows)
    inner_df.to_csv(f"{out}/inner_validation_by_fold.csv", index=False)
    dev_df.to_csv(f"{out}/dev_eval_by_fold.csv", index=False)
    lam_df.to_csv(f"{out}/lambda_sensitivity_by_fold.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(f"{out}/selected_lambda_epoch.csv", index=False)
    pooled_df = pd.DataFrame([{"seed": sd, **evaluate(*[np.concatenate(v) for v in dev_pred[sd]])} for sd in seeds])
    pooled_df.to_csv(f"{out}/dev_eval_pooled_by_seed.csv", index=False)

    def summarize(d):
        per_seed = d.groupby("seed")[metric_keys].mean()
        return {k: {"mean": float(per_seed[k].mean()), "std": float(per_seed[k].std(ddof=1)) if len(per_seed) > 1 else 0.0}
                for k in metric_keys}
    lam_summary = {str(l): summarize(lam_df[lam_df["lambda"] == l]) for l in LAMBDAS}
    summary = {
        "validation_inner": summarize(inner_df),
        "dev_eval_heldout_acq1to5": summarize(pooled_df),
        "dev_eval_equal_weight_products": summarize(dev_df),
        "lambda_sensitivity_inner": {l: {k: v[k] for k in ("selection_score", "low_level_detection", "false_alarm")}
                                     for l, v in lam_summary.items()},
        "selected": sel_rows,
        "settings": {"seeds": seeds, "max_epochs": epochs, "batch": BATCH, "lr": LR, "lambdas": LAMBDAS,
                     "loss": "cross-entropy + lambda * MSE", "quick_run": args.quick},
    }

    # loss curves: mean over inner folds, first seed, selected lambda of each outer fold
    sel0 = {r["outer_fold"]: r["selected_lambda"] for r in sel_rows if r["seed"] == seeds[0]}
    c0 = curves[(curves.seed == seeds[0]) & (curves.apply(lambda r: r["lambda"] == sel0[r["outer_fold"]], axis=1))]
    c0 = c0.groupby("epoch")[["train_ce", "val_ce", "train_mse"]].mean()
    plt.figure(figsize=(5.5, 3.4))
    plt.plot(c0.index, c0.train_ce, label="training (cross-entropy)", color="#2370cd")
    plt.plot(c0.index, c0.val_ce, label="validation (cross-entropy)", color="#d1495b")
    plt.plot(c0.index, c0.train_mse, label="training (MSE)", color="#2370cd", linestyle="--")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(frameon=False)
    plt.title(f"M1 loss, mean over inner folds (seed {seeds[0]}, selected λ)", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{out}/fig_m1_loss_curves.png", dpi=200); plt.close()

    det = backend.detection_only(cost_model)
    summary["cost"] = backend.cost(det, out)                           # detection path, as deployed
    summary["cost"]["params_training_with_reg_head"] = backend.n_params(cost_model)
    os.replace(f"{out}/m0.onnx", f"{out}/m1_fp32.onnx")
    summary["cost"]["train_time_s_per_final_run_mean"] = float(np.mean(train_times))
    summary["cost"]["peak_process_memory_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    summary["environment"] = {"python": platform.python_version(), "cpu": cpu_name(),
                              "total_runtime_min": (time.time() - t_start) / 60}
    try:
        import torch, onnxruntime
        summary["environment"].update({"torch": torch.__version__, "onnxruntime": onnxruntime.__version__})
    except Exception:
        pass
    with open(f"{out}/summary_m1.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== M1 results (mean ± std over seeds; acquisition 6 not used) ===")
    show = ["selection_score", "low_level_detection", "detect_5", "detect_10", "detect_25", "detect_50",
            "false_alarm", "balanced_accuracy", "f1", "accuracy"]
    print(f"{'metric':22s} {'inner validation':>18s} {'held-out, pooled':>20s}")
    for k in show:
        v, d = summary["validation_inner"][k], summary["dev_eval_heldout_acq1to5"][k]
        print(f"{k:22s} {v['mean']:.3f} ± {v['std']:.3f}     {d['mean']:.3f} ± {d['std']:.3f}")
    print("\nLambda sensitivity (inner validation, selection score):",
          {l: round(v["selection_score"]["mean"], 3) for l, v in lam_summary.items()})
    print("Selected (lambda, epoch):", [(r["selected_lambda"], r["selected_epoch"]) for r in sel_rows])
    print("Cost:", json.dumps(summary["cost"], indent=1))
    print("Environment:", summary["environment"])
    print(f"\nAll outputs saved in {out}/")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_m1")
    ap.add_argument("--quick", action="store_true", help="short check: 1 seed, 2 outer folds, 3 epochs")
    run(ap.parse_args(), M1Backend())
