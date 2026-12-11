"""Item 2, Milestone 2, Step 2: train and evaluate the M0 baseline.

Protocol (report Sections 3.4 and 4.1):
  * nested Leave-One-Product-Out; acquisition 6 (test) is NOT used here
  * for each seed and outer fold: train on each of the 6 inner folds, score every epoch on the
    inner validation product, average the selection score over the 6 inner folds, pick the best
    epoch (earliest one if tied), then retrain on all 6 development products for that many epochs
  * reported validation performance = inner-validation metrics at the selected epoch
  * development evaluation = final model on the held-out product, acquisitions 1-5 (exploratory)
  * simple reference = majority-class predictor
  * training settings = pilot settings (Adam, lr 1e-3, batch 64, up to 50 epochs, plain
    cross-entropy, seeds 0, 1, 2)

Run in Google Colab (upload this file, the src folder and the dataset CSV):
  !pip install torchinfo onnx onnxruntime onnxscript
  !python train_m0.py --data adulteration_dataset_26_08_2021.csv --quick   # short check (~2 min)
  !python train_m0.py --data adulteration_dataset_26_08_2021.csv           # full run
"""
import argparse, io, json, os, platform, resource, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.splits import load, make_splits, KEEP
from src.metrics import evaluate

SEEDS = [0, 1, 2]
EPOCHS = 50
BATCH = 64
LR = 1e-3
OVERFIT_PER_CLASS = 16   # overfit-one-batch: 16 pure + 16 adulterated training spectra
OVERFIT_STEPS = 500


def standardize(Xtr, *others):
    """Per-band standardization with mean and std of the training data only."""
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-8
    return [(Xtr - mean) / std] + [(X - mean) / std for X in others]


class TorchBackend:
    """Everything that needs PyTorch is kept here."""

    def __init__(self):
        import torch, torch.nn as nn
        from src.model_m0 import CNN1D
        self.torch, self.nn, self.CNN1D = torch, nn, CNN1D

    def new_model(self, seed):
        self.torch.manual_seed(seed); np.random.seed(seed)
        return self.CNN1D()

    def fit(self, model, Xtr, ytr, epochs, seed, Xva=None, yva=None, cva=None):
        """Train for `epochs` epochs. If validation data are given, evaluate after every epoch."""
        torch = self.torch
        opt = torch.optim.Adam(model.parameters(), lr=LR); lossf = self.nn.CrossEntropyLoss()
        Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
        g = torch.Generator().manual_seed(seed)       # seed controls batch order
        rows = []
        for ep in range(1, epochs + 1):
            model.train(); perm = torch.randperm(len(yt), generator=g); total = 0.0
            for i in range(0, len(yt), BATCH):
                b = perm[i:i + BATCH]
                opt.zero_grad(); loss = lossf(model(Xt[b]), yt[b]); loss.backward(); opt.step()
                total += loss.item() * len(b)
            row = {"epoch": ep, "train_loss": total / len(yt)}
            if Xva is not None:
                logits = self.logits(model, Xva)
                row["val_loss"] = lossf(torch.tensor(logits), torch.tensor(yva, dtype=torch.long)).item()
                row.update(evaluate(yva, logits.argmax(1), cva))
            rows.append(row)
        return rows

    def logits(self, model, X):
        model.eval()
        with self.torch.no_grad():
            return model(self.torch.tensor(X, dtype=self.torch.float32)).numpy()

    def overfit_one_batch(self, Xb, yb):
        torch = self.torch
        model = self.new_model(0)
        opt = torch.optim.Adam(model.parameters(), lr=LR); lossf = self.nn.CrossEntropyLoss()
        xb, ybt = torch.tensor(Xb, dtype=torch.float32), torch.tensor(yb, dtype=torch.long)
        for _ in range(OVERFIT_STEPS):
            opt.zero_grad(); loss = lossf(model(xb), ybt); loss.backward(); opt.step()
        acc = float((self.logits(model, Xb).argmax(1) == yb).mean())
        return loss.item(), acc

    def cost(self, model, out_dir):
        """Parameters, MACs, file sizes and ONNX Runtime CPU latency (proposal protocol)."""
        torch = self.torch
        from src.model_m0 import macs_without_bias
        model.eval(); x = torch.randn(1, 128)
        res = {"params": int(sum(p.numel() for p in model.parameters())),
               "macs_without_bias": macs_without_bias()}
        try:
            from torchinfo import summary
            res["macs_torchinfo"] = int(summary(model, input_size=(1, 128), verbose=0).total_mult_adds)
        except Exception as e:
            res["macs_torchinfo"] = f"not measured ({e.__class__.__name__})"
        buf = io.BytesIO(); torch.save(model.state_dict(), buf); res["state_dict_kb"] = buf.tell() / 1024
        path = os.path.join(out_dir, "m0.onnx")
        try:
            try:
                torch.onnx.export(model, x, path, input_names=["x"], output_names=["logits"], dynamo=False)
            except TypeError:                     # older PyTorch without the `dynamo` argument
                torch.onnx.export(model, x, path, input_names=["x"], output_names=["logits"])
        except Exception:
            torch.onnx.export(model, (x,), path, input_names=["x"], output_names=["logits"], dynamo=True)
        res["onnx_kb"] = os.path.getsize(path) / 1024
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        xn = x.numpy(); medians = []
        for _ in range(3):                                  # 3 sessions
            sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            name = sess.get_inputs()[0].name
            for _ in range(100):                            # warm-up
                sess.run(None, {name: xn})
            t = []
            for _ in range(1000):                           # timed runs, batch size 1
                t0 = time.perf_counter(); sess.run(None, {name: xn}); t.append((time.perf_counter() - t0) * 1000)
            medians.append(float(np.median(t)))
        res["latency_ms_per_session"] = [round(m, 4) for m in medians]
        res["latency_ms_mean_of_medians"] = float(np.mean(medians))
        res["onnx_check_max_abs_diff"] = float(np.abs(sess.run(None, {name: xn})[0] - self.logits(model, xn)).max())
        return res


def mean_over(dicts, keys):
    """Mean of each key over a list of metric dicts, ignoring levels a product does not have."""
    return {k: float(np.nanmean([d[k] for d in dicts])) for k in keys}


def run(args, backend):
    t_start = time.time()
    seeds, outers, epochs = (SEEDS[:1], KEEP[:2], 3) if args.quick else (SEEDS, KEEP, EPOCHS)
    out = args.out + ("_quick" if args.quick else ""); os.makedirs(out, exist_ok=True)

    df = load(args.data); s = make_splits(df)                    # same split as make_splits.py
    bands = [c for c in df.columns if c.endswith("nm")]; assert len(bands) == 128
    dfi = df.set_index("row_id")
    X_all = dfi[bands].values.astype(np.float32); y_all = dfi["label"].values
    c_all = dfi["Concentration_Class"].values; pos = pd.Series(np.arange(len(dfi)), index=dfi.index)
    idx = {k: pos[g.row_id].values for k, g in s.groupby(["outer_fold", "inner_fold", "role"])}
    acq = dfi["Acquisition"].values          # safety check: nothing used here comes from acquisition 6
    assert all((acq[v] <= 5).all() for k, v in idx.items() if k[2] != "final_test")
    metric_keys = list(evaluate([0, 1], [0, 1], [0, 5]).keys())

    # 1. overfit-one-batch test: training data of the first outer fold, both classes
    tr = idx[(KEEP[0], "-", "final_train")]
    Xtr, = standardize(X_all[tr]); ytr = y_all[tr]
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.where(ytr == c)[0], OVERFIT_PER_CLASS, replace=False) for c in (0, 1)])
    of_loss, of_acc = backend.overfit_one_batch(Xtr[pick], ytr[pick])
    print(f"Overfit-one-batch ({2 * OVERFIT_PER_CLASS} training spectra, {OVERFIT_STEPS} steps): "
          f"loss {of_loss:.4f}, accuracy {of_acc:.0%} -> {'PASS' if of_acc == 1.0 else 'FAIL'}")

    curves, inner_rows, dev_rows, maj_inner, maj_dev, sel_rows, train_times = [], [], [], [], [], [], []
    dev_pred = {seed: ([], [], []) for seed in seeds}   # pooled held-out predictions per seed: y, pred, conc
    cost_model = None
    for seed in seeds:
        for outer in outers:
            inners = [p for p in KEEP if p != outer]
            per_inner = {}
            for inner in inners:
                tr, va = idx[(outer, inner, "inner_train")], idx[(outer, inner, "inner_val")]
                Xtr, Xva = standardize(X_all[tr], X_all[va])
                rows = backend.fit(backend.new_model(seed), Xtr, y_all[tr], epochs, seed, Xva, y_all[va], c_all[va])
                per_inner[inner] = rows
                curves += [{"seed": seed, "outer_fold": outer, "inner_fold": inner, **r} for r in rows]
                if seed == seeds[0]:                       # majority-class reference (no randomness)
                    maj = int(np.bincount(y_all[tr]).argmax())
                    maj_inner.append(evaluate(y_all[va], np.full(len(va), maj), c_all[va]))
            # epoch selection: mean selection score over the 6 inner folds, earliest best epoch
            mean_score = np.mean([[r["selection_score"] for r in per_inner[i]] for i in inners], axis=0)
            best = int(np.argmax(mean_score)) + 1
            sel_rows.append({"seed": seed, "outer_fold": outer, "selected_epoch": best,
                             "mean_inner_selection_score": float(mean_score[best - 1])})
            inner_rows.append({"seed": seed, "outer_fold": outer, "selected_epoch": best,
                               **mean_over([per_inner[i][best - 1] for i in inners], metric_keys)})
            # final retraining on all 6 development products, then the exploratory development evaluation
            tr, dv = idx[(outer, "-", "final_train")], idx[(outer, "-", "dev_eval")]
            Xtr, Xdv = standardize(X_all[tr], X_all[dv])
            model = backend.new_model(seed); t0 = time.time()
            backend.fit(model, Xtr, y_all[tr], best, seed)
            train_times.append(time.time() - t0)
            pred = backend.logits(model, Xdv).argmax(1)
            dev_rows.append({"seed": seed, "outer_fold": outer, "selected_epoch": best,
                             **evaluate(y_all[dv], pred, c_all[dv])})
            for lst, v in zip(dev_pred[seed], (y_all[dv], pred, c_all[dv])):
                lst.append(v)
            if seed == seeds[0]:
                maj = int(np.bincount(y_all[tr]).argmax())
                maj_dev.append(evaluate(y_all[dv], np.full(len(dv), maj), c_all[dv]))
            if cost_model is None:
                cost_model = model
            print(f"seed {seed} | held-out {outer:16s} | epoch {best:2d} | inner score {mean_score[best - 1]:.3f}"
                  f" | dev: low-level {dev_rows[-1]['low_level_detection']:.3f}, false alarm {dev_rows[-1]['false_alarm']:.3f}")

    # save per-fold results
    curves = pd.DataFrame(curves); curves.to_csv(f"{out}/curves_m0.csv", index=False)
    inner_df, dev_df = pd.DataFrame(inner_rows), pd.DataFrame(dev_rows)
    inner_df.to_csv(f"{out}/inner_validation_by_fold.csv", index=False)
    dev_df.to_csv(f"{out}/dev_eval_by_fold.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(f"{out}/selected_epochs.csv", index=False)

    # held-out results pooled over all held-out spectra of a seed (proposal rule), then mean and std over seeds
    pooled_df = pd.DataFrame([{"seed": sd, **evaluate(*[np.concatenate(v) for v in dev_pred[sd]])} for sd in seeds])
    pooled_df.to_csv(f"{out}/dev_eval_pooled_by_seed.csv", index=False)
    # inner validation: equal-weight average over folds (as used for epoch selection), then mean and std over seeds
    def summarize(d):
        per_seed = d.groupby("seed")[metric_keys].mean()
        return {k: {"mean": float(per_seed[k].mean()), "std": float(per_seed[k].std(ddof=1)) if len(per_seed) > 1 else 0.0}
                for k in metric_keys}
    summary = {
        "overfit_one_batch": {"loss": of_loss, "accuracy": of_acc, "pass": of_acc == 1.0},
        "validation_inner": summarize(inner_df),
        "majority_reference_inner": mean_over(maj_inner, metric_keys),
        "dev_eval_heldout_acq1to5": summarize(pooled_df),
        "dev_eval_equal_weight_products": summarize(dev_df),
        "majority_reference_dev": evaluate(np.concatenate(dev_pred[seeds[0]][0]),
                                           np.ones(sum(len(v) for v in dev_pred[seeds[0]][0]), dtype=int),  # majority class = adulterated in every fold
                                           np.concatenate(dev_pred[seeds[0]][2])),
        "selected_epochs": [r["selected_epoch"] for r in sel_rows],
        "settings": {"seeds": seeds, "max_epochs": epochs, "batch": BATCH, "lr": LR, "optimizer": "Adam",
                     "loss": "cross-entropy (no class weights)", "quick_run": args.quick},
    }

    # loss curves: mean over all inner folds, first seed
    c0 = curves[curves.seed == seeds[0]].groupby("epoch")[["train_loss", "val_loss"]].mean()
    plt.figure(figsize=(5.5, 3.4))
    plt.plot(c0.index, c0.train_loss, label="training", color="#2370cd")
    plt.plot(c0.index, c0.val_loss, label="validation", color="#d1495b")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy loss"); plt.legend(frameon=False)
    plt.title(f"M0 loss, mean over {len(outers) * 6} inner folds (seed {seeds[0]})", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{out}/fig_m0_loss_curves.png", dpi=200); plt.close()

    # computational cost
    summary["cost"] = backend.cost(cost_model, out)
    summary["cost"]["train_time_s_per_final_run_mean"] = float(np.mean(train_times))
    summary["cost"]["peak_process_memory_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    summary["environment"] = {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
                              "total_runtime_min": (time.time() - t_start) / 60}
    try:
        import torch, onnxruntime
        summary["environment"].update({"torch": torch.__version__, "onnxruntime": onnxruntime.__version__})
    except Exception:
        pass
    with open(f"{out}/summary_m0.json", "w") as f:
        json.dump(summary, f, indent=2)

    # print the main table
    print("\n=== M0 results (mean ± std over seeds; acquisition 6 not used) ===")
    show = ["selection_score", "low_level_detection", "detect_5", "detect_10", "detect_25", "detect_50",
            "false_alarm", "balanced_accuracy", "f1", "accuracy"]
    print(f"{'metric':22s} {'inner validation':>18s} {'majority':>9s} {'held-out, pooled':>20s} {'majority':>9s}")
    for k in show:
        v, d = summary["validation_inner"][k], summary["dev_eval_heldout_acq1to5"][k]
        print(f"{k:22s} {v['mean']:.3f} ± {v['std']:.3f}    {summary['majority_reference_inner'][k]:.3f}"
              f"     {d['mean']:.3f} ± {d['std']:.3f}     {summary['majority_reference_dev'][k]:.3f}")
    print("\nSelected epochs:", summary["selected_epochs"])
    print("Cost:", json.dumps(summary["cost"], indent=1))
    print("Environment:", summary["environment"])
    print(f"\nAll outputs saved in {out}/")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_m0")
    ap.add_argument("--quick", action="store_true", help="short check: 1 seed, 2 outer folds, 3 epochs")
    run(ap.parse_args(), TorchBackend())
