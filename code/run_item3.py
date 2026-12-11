"""Item 3 (Milestone 3): M0, M1, M1-shuffled (ablation, E4), M2 (INT8 PTQ) and cost, on validation data.

Acquisition 6 (test) is NOT used. Held-out results use the held-out product, acquisitions 1-5.
Stages (each saves to --out as soon as it finishes; rerunning the command resumes):
  1. rebuild the 21 final M0 and M1 models from their selected epochs / (lambda, epoch) and check
     that they reproduce the saved held-out results
  2. E4 ablation: M1-shuffled. Recorded concentrations are permuted at the mixture level within each
     product (no mixture keeps its own value); pure spectra keep 0. lambda = M1's lambda for the same
     seed and outer fold; epoch selected on the inner folds as for M1; also evaluated at M1's epoch
  3. M2: M1's detection path -> FP32 ONNX (checked against PyTorch) -> static INT8 PTQ (ONNX Runtime,
     per-tensor, MinMax, calibration on the training data). Fallback rule: the six inner-fold M1 models
     are quantized and scored on their inner validation products; if, averaged over these folds,
     INT8 loses > 2 pp low-level detection or adds > 2 pp false alarms vs FP32, per-channel is used
  4. cost in one session: parameters, MACs, ONNX size, latency (1 thread, batch 1, 100 warm-up,
     1,000 timed runs, 3 rounds, median and IQR), peak inference memory (separate processes)
  5. tables and figures

Colab:
  from google.colab import drive; drive.mount('/content/drive')
  !pip install torchinfo onnx onnxruntime onnxscript
  !python run_item3.py --data adulteration_dataset_26_08_2021.csv --quick      # short check
  !python run_item3.py --data adulteration_dataset_26_08_2021.csv              # full run
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.splits import load, make_splits, KEEP
from src.metrics import evaluate
from train_m0 import SEEDS, EPOCHS, standardize, TorchBackend
from train_m1 import M1Backend
from retrain_m1_final import FULL_RUN as M1_RUN          # (lambda, epoch, expected low-level, expected FA)

M0_EPOCHS = [39, 9, 1, 9, 4, 2, 11, 46, 9, 1, 8, 5, 1, 19, 6, 15, 2, 7, 5, 1, 7]     # seed x KEEP order
M0_EXPECTED = [(0.0, 0.0), (1.0, 0.912), (1.0, 1.0), (0.996, 0.68), (1.0, 1.0), (0.896, 1.0), (0.662, 0.12),
               (0.0, 0.032), (1.0, 1.0), (1.0, 1.0), (0.712, 0.0), (1.0, 0.512), (0.964, 1.0), (0.352, 0.12),
               (0.0, 0.032), (1.0, 0.648), (1.0, 1.0), (0.884, 0.672), (1.0, 0.936), (0.748, 1.0), (0.744, 0.128)]
TOL = 0.02                     # PTQ tolerance: 2 percentage points
KEYS = ["selection_score", "low_level_detection", "detect_5", "detect_10", "detect_25", "detect_50",
        "false_alarm", "balanced_accuracy", "f1", "accuracy"]


# ----------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, path):
        df = load(path); s = make_splits(df)
        bands = [c for c in df.columns if c.endswith("nm")]; dfi = df.set_index("row_id")
        self.X = dfi[bands].values.astype(np.float32); self.y = dfi["label"].values
        self.c = dfi["Concentration_Class"].values; self.r = (dfi["Concentration"].values / 100).astype(np.float32)
        self.product = dfi["product"].values; self.rec = dfi["Concentration"].round(2).values
        self.acq = dfi["Acquisition"].values
        pos = pd.Series(np.arange(len(dfi)), index=dfi.index)
        self.idx = {k: pos[g.row_id].values for k, g in s.groupby(["outer_fold", "inner_fold", "role"])}
        acq = dfi["Acquisition"].values
        assert all((acq[v] <= 5).all() for k, v in self.idx.items() if k[2] != "final_test")
        self.used = {k: v for k, v in self.idx.items() if k[2] != "final_test"}   # final_test is never read

    def get(self, outer, inner, role):
        return self.used[(outer, inner, role)]

    def shuffled_targets(self, seed):
        """Mixture-level, within-product permutation of recorded concentrations (derangement)."""
        r = self.r.copy()
        for k, p in enumerate(sorted(set(self.product))):
            m = (self.product == p) & (self.y == 1)
            vals = np.array(sorted(set(self.rec[m & (self.acq <= 5)])))   # values from acquisitions 1-5 only
            m = m & (self.acq <= 5)                                         # targets set for acquisitions 1-5 only
            if len(vals) < 2:
                continue
            rng = np.random.default_rng(1000 * seed + k)
            while True:
                perm = rng.permutation(len(vals))
                if not (perm == np.arange(len(vals))).any():
                    break
            mapping = dict(zip(vals, vals[perm]))
            r[m] = np.array([mapping[v] for v in self.rec[m]], dtype=np.float32) / 100
        return r


def pooled(per_seed):
    """per_seed: {seed: [(y, pred, conc), ...]} -> DataFrame of pooled metrics per seed."""
    return pd.DataFrame([{"seed": s, **evaluate(*[np.concatenate([t[i] for t in L]) for i in range(3)])}
                         for s, L in per_seed.items()])


def ms(d, k):
    v = d[k].values
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


# ---------------------------------------------------------------------------------------- ONNX / PTQ
class Onnx:
    def __init__(self, torch):
        import onnxruntime as ort
        from onnxruntime import quantization as q
        self.torch, self.ort, self.q = torch, ort, q

    def export(self, det, path):
        torch = self.torch; det.eval(); x = torch.randn(1, 128)
        kw = dict(input_names=["x"], output_names=["logits"], dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}})
        try:
            torch.onnx.export(det, x, path, dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(det, x, path, **kw)

    def session(self, path, profile=False):
        so = self.ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        so.enable_profiling = profile
        return self.ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    def logits(self, path, X):
        s = self.session(path); n = s.get_inputs()[0].name
        return np.concatenate([s.run(None, {n: X[i:i + 512]})[0] for i in range(0, len(X), 512)])

    def quantize(self, fp32, int8, Xcal, per_channel):
        q = self.q

        class Reader(q.CalibrationDataReader):
            def __init__(self):
                self.it = iter([{"x": Xcal[i:i + 64]} for i in range(0, len(Xcal), 64)])

            def get_next(self):
                return next(self.it, None)

        src = fp32
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            pre = fp32.replace(".onnx", "_pre.onnx"); quant_pre_process(fp32, pre); src = pre
        except Exception:
            pass
        q.quantize_static(src, int8, Reader(), quant_format=q.QuantFormat.QDQ, per_channel=per_channel,
                          activation_type=q.QuantType.QUInt8, weight_type=q.QuantType.QInt8,
                          calibrate_method=q.CalibrationMethod.MinMax)

    def executed_ops(self, path):
        s = self.session(path, profile=True); n = s.get_inputs()[0].name
        s.run(None, {n: np.zeros((1, 128), np.float32)}); prof = s.end_profiling()
        with open(prof) as f:
            ev = json.load(f)
        os.remove(prof)
        return sorted({e["args"]["op_name"] for e in ev if e.get("cat") == "Node" and "op_name" in e.get("args", {})})


# ---------------------------------------------------------------------------------------------- main
def main(a):
    t_start = time.time()
    seeds, outers, epochs = (SEEDS[:1], KEEP[:1], 3) if a.quick else (SEEDS, KEEP, EPOCHS)
    out = a.out + ("_quick" if a.quick else ""); mdir = f"{out}/models"; os.makedirs(mdir, exist_ok=True)
    D = Data(a.data); b0, b1 = TorchBackend(), M1Backend(); torch = b1.torch; O = Onnx(torch)
    log = open(f"{out}/log.txt", "a")

    def say(msg):
        print(msg); log.write(msg + "\n"); log.flush()

    def k_of(seed, outer):
        return seed * len(KEEP) + KEEP.index(outer)

    # -------- stage 1: rebuild M0 and M1 final models, check against the saved results
    f1 = f"{out}/stage1_rebuild.csv"
    if not os.path.exists(f1):
        rows = []
        for seed in seeds:
            for outer in outers:
                k = k_of(seed, outer); tr, dv = D.get(outer, "-", "final_train"), D.get(outer, "-", "dev_eval")
                Xtr, Xdv = standardize(D.X[tr], D.X[dv])
                m0 = b0.new_model(seed); b0.fit(m0, Xtr, D.y[tr], M0_EPOCHS[k], seed)
                lam, ep, el, ef = M1_RUN[seed][KEEP.index(outer)]
                m1 = b1.new_model(seed); b1.fit(m1, Xtr, D.y[tr], D.r[tr], lam, ep, seed)
                torch.save(m0.state_dict(), f"{mdir}/m0_s{seed}_{outer}.pt"); b1.save(m1, f"{mdir}/m1_s{seed}_{outer}.pt")
                for name, model, exp in (("M0", m0, M0_EXPECTED[k]), ("M1", m1, (el, ef))):
                    met = evaluate(D.y[dv], (b0 if name == "M0" else b1).logits(model, Xdv).argmax(1), D.c[dv])
                    ok = round(met["low_level_detection"], 3) == exp[0] and round(met["false_alarm"], 3) == exp[1]
                    rows.append({"model": name, "seed": seed, "outer_fold": outer, "match": ok, **met})
        pd.DataFrame(rows).to_csv(f1, index=False)
    r1 = pd.read_csv(f1)
    say(f"Stage 1: rebuilt models reproduce saved results: {int(r1.match.sum())}/{len(r1)}")
    if not r1.match.all():
        say("WARNING: some rebuilt models differ from the saved results (see stage1_rebuild.csv)")

    def load_m0(seed, outer):
        m = b0.CNN1D(); m.load_state_dict(torch.load(f"{mdir}/m0_s{seed}_{outer}.pt")); return m.eval()

    def load_m1(seed, outer):
        m = b1.M1(); m.load_state_dict(torch.load(f"{mdir}/m1_s{seed}_{outer}.pt")); return m.eval()

    # -------- stage 2: ablation E4, M1-shuffled
    for seed in seeds:
        r_sh = D.shuffled_targets(seed)
        for outer in outers:
            f2 = f"{out}/stage2_shuffled_s{seed}_{outer}.csv"
            if os.path.exists(f2):
                continue
            lam, m1_ep = M1_RUN[seed][KEEP.index(outer)][:2]
            inners = [p for p in KEEP if p != outer]; curves = []
            for inner in inners:
                tr, va = D.get(outer, inner, "inner_train"), D.get(outer, inner, "inner_val")
                Xtr, Xva = standardize(D.X[tr], D.X[va])
                curves.append([r["selection_score"] for r in
                               b1.fit(b1.new_model(seed), Xtr, D.y[tr], r_sh[tr], lam, epochs, seed, Xva, D.y[va], D.c[va])])
            score = np.mean(curves, axis=0); ep = int(np.argmax(score)) + 1
            tr, dv = D.get(outer, "-", "final_train"), D.get(outer, "-", "dev_eval")
            Xtr, Xdv = standardize(D.X[tr], D.X[dv]); rows = []
            for variant, e in (("selected", ep), ("matched", min(m1_ep, epochs))):
                m = b1.new_model(seed); b1.fit(m, Xtr, D.y[tr], r_sh[tr], lam, e, seed)
                pred = b1.logits(m, Xdv).argmax(1)
                rows.append({"seed": seed, "outer_fold": outer, "variant": variant, "lambda": lam, "epoch": e,
                             "inner_score": float(score[e - 1]), **evaluate(D.y[dv], pred, D.c[dv])})
                np.save(f"{out}/pred_shuffled_{variant}_s{seed}_{outer}.npy", pred)
            pd.DataFrame(rows).to_csv(f2, index=False)
            say(f"Stage 2: M1-shuffled seed {seed} {outer}: epoch {ep} (M1: {m1_ep})  "
                f"({(time.time() - t_start) / 60:.1f} min)")

    # -------- stage 3: M2 (INT8 PTQ) with the inner-validation fallback rule
    for seed in seeds:
        for outer in outers:
            f3 = f"{out}/stage3_m2_s{seed}_{outer}.json"
            if os.path.exists(f3):
                continue
            lam, ep = M1_RUN[seed][KEEP.index(outer)][:2]
            inner_rows = []
            for inner in [p for p in KEEP if p != outer]:               # fallback check on inner validation
                tr, va = D.get(outer, inner, "inner_train"), D.get(outer, inner, "inner_val")
                Xtr, Xva = standardize(D.X[tr], D.X[va])
                m = b1.new_model(seed); b1.fit(m, Xtr, D.y[tr], D.r[tr], lam, min(ep, epochs), seed)
                p32 = f"{mdir}/tmp_fp32.onnx"; O.export(b1.detection_only(m), p32)
                res = {"inner_fold": inner, **{f"fp32_{k}": v for k, v in
                                              evaluate(D.y[va], O.logits(p32, Xva).argmax(1), D.c[va]).items()}}
                for pc in (False, True):
                    p8 = f"{mdir}/tmp_int8.onnx"; O.quantize(p32, p8, Xtr, pc)
                    tag = "pc" if pc else "pt"
                    res.update({f"{tag}_{k}": v for k, v in evaluate(D.y[va], O.logits(p8, Xva).argmax(1), D.c[va]).items()})
                inner_rows.append(res)
            ir = pd.DataFrame(inner_rows)
            loss_pt = ir.fp32_low_level_detection.mean() - ir.pt_low_level_detection.mean()
            fa_pt = ir.pt_false_alarm.mean() - ir.fp32_false_alarm.mean()
            per_channel = bool(loss_pt > TOL or fa_pt > TOL)
            loss_pc = ir.fp32_low_level_detection.mean() - ir.pc_low_level_detection.mean()
            fa_pc = ir.pc_false_alarm.mean() - ir.fp32_false_alarm.mean()
            # final M2 from the final M1 model
            tr, dv = D.get(outer, "-", "final_train"), D.get(outer, "-", "dev_eval")
            Xtr, Xdv = standardize(D.X[tr], D.X[dv])
            m1 = load_m1(seed, outer); det = b1.detection_only(m1)
            p32 = f"{mdir}/m1_fp32_s{seed}_{outer}.onnx"; O.export(det, p32)
            with torch.no_grad():
                ref = det(torch.tensor(Xdv)).numpy()
            l32 = O.logits(p32, Xdv)
            p8 = f"{mdir}/m2_int8_s{seed}_{outer}.onnx"; O.quantize(p32, p8, Xtr, per_channel)
            pred = O.logits(p8, Xdv).argmax(1); np.save(f"{out}/pred_m2_s{seed}_{outer}.npy", pred)
            p8o = f"{mdir}/m2_int8_other_s{seed}_{outer}.onnx"; O.quantize(p32, p8o, Xtr, not per_channel)
            pred_o = O.logits(p8o, Xdv).argmax(1)
            res = {"seed": seed, "outer_fold": outer, "per_channel": per_channel,
                   "inner_loss_low_pt": float(loss_pt), "inner_fa_rise_pt": float(fa_pt),
                   "inner_loss_low_pc": float(loss_pc), "inner_fa_rise_pc": float(fa_pc),
                   "fallback_missed_tolerance": bool(per_channel and (loss_pc > TOL or fa_pc > TOL)),
                   "fp32_onnx_vs_torch_max_abs_diff": float(np.abs(l32 - ref).max()),
                   "fp32_onnx_same_predictions": bool((l32.argmax(1) == ref.argmax(1)).all()),
                   "m2": evaluate(D.y[dv], pred, D.c[dv]),
                   "m2_other_mode": evaluate(D.y[dv], pred_o, D.c[dv])}
            ir.to_csv(f3.replace(".json", "_inner.csv"), index=False)
            with open(f3, "w") as f:
                json.dump(res, f, indent=1)
            say(f"Stage 3: M2 seed {seed} {outer}: {'per-channel' if per_channel else 'per-tensor'} "
                f"(inner, INT8 vs FP32: low-level {-loss_pt * 100:+.1f} pp, false alarm {fa_pt * 100:+.1f} pp)  "
                f"({(time.time() - t_start) / 60:.1f} min)")

    # -------- held-out (acquisitions 1-5) results: M0, M1, M1-shuffled, M2, pooled per seed
    preds = {m: {s: [] for s in seeds} for m in ("M0", "M1", "M1-shuffled", "M1-shuffled (matched epoch)", "M2")}
    for seed in seeds:
        for outer in outers:
            dv = D.get(outer, "-", "dev_eval"); tr = D.get(outer, "-", "final_train")
            _, Xdv = standardize(D.X[tr], D.X[dv]); y, c = D.y[dv], D.c[dv]
            preds["M0"][seed].append((y, b0.logits(load_m0(seed, outer), Xdv).argmax(1), c))
            preds["M1"][seed].append((y, b1.logits(load_m1(seed, outer), Xdv).argmax(1), c))
            preds["M1-shuffled"][seed].append((y, np.load(f"{out}/pred_shuffled_selected_s{seed}_{outer}.npy"), c))
            preds["M1-shuffled (matched epoch)"][seed].append((y, np.load(f"{out}/pred_shuffled_matched_s{seed}_{outer}.npy"), c))
            preds["M2"][seed].append((y, np.load(f"{out}/pred_m2_s{seed}_{outer}.npy"), c))
    P = {m: pooled(v) for m, v in preds.items()}
    for m, d in P.items():
        d.to_csv(f"{out}/heldout_pooled_{m.replace(' ', '_').replace('(', '').replace(')', '')}.csv", index=False)

    # -------- stage 4: cost, measured in one session on one model set (seed 0, first outer fold)
    s0, o0 = seeds[0], outers[0]
    p_m0 = f"{mdir}/cost_m0_fp32.onnx"; O.export(load_m0(s0, o0), p_m0)
    p_m1 = f"{mdir}/m1_fp32_s{s0}_{o0}.onnx"; p_m2 = f"{mdir}/m2_int8_s{s0}_{o0}.onnx"
    paths = {"M0": p_m0, "M1": p_m1, "M2": p_m2}
    try:
        from torchinfo import summary
        macs = int(summary(load_m0(s0, o0), input_size=(1, 128), verbose=0).total_mult_adds)
    except Exception:
        macs = None
    times = {m: [] for m in paths}; round_medians = {m: [] for m in paths}
    x1 = np.random.default_rng(0).standard_normal((1, 128)).astype(np.float32)
    for _ in range(3):                                    # 3 rounds, models interleaved
        for m, p in paths.items():
            s = O.session(p); n = s.get_inputs()[0].name
            for _ in range(100):
                s.run(None, {n: x1})
            t = []
            for _ in range(1000):
                t0 = time.perf_counter(); s.run(None, {n: x1}); t.append((time.perf_counter() - t0) * 1000)
            times[m] += t; round_medians[m].append(float(np.median(t)))
    child = ("import sys,numpy as np,onnxruntime as ort\n"  # VmHWM: peak RSS of this process only (ru_maxrss would include the parent)
             ""
             "so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1\n"
             "p=sys.argv[1]\n"
             "if p!='none':\n s=ort.InferenceSession(p,so,providers=['CPUExecutionProvider']);n=s.get_inputs()[0].name\n"
             " x=np.zeros((1,128),np.float32)\n for _ in range(100): s.run(None,{n:x})\n"
             "print([int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmHWM')][0]/1024)\n")
    mem = {}
    for m, p in [("runtime only", "none")] + list(paths.items()):
        vals = [float(subprocess.run([sys.executable, "-c", child, p], capture_output=True, text=True).stdout.strip())
                for _ in range(3)]
        mem[m] = float(np.median(vals))
    cost = {}
    for m, p in paths.items():
        t = np.array(times[m])
        cost[m] = {"params_detection_path": 49154, "macs": macs, "onnx_mb": os.path.getsize(p) / 1e6,
                   "latency_median_ms": float(np.median(t)),
                   "latency_iqr_ms": float(np.percentile(t, 75) - np.percentile(t, 25)),
                   "latency_round_medians_ms": round_medians[m],
                   "peak_inference_memory_mb": mem[m], "memory_above_runtime_mb": mem[m] - mem["runtime only"]}
    cost["M1"]["params_training_with_reg_head"] = 49219
    cost["runtime_only_memory_mb"] = mem["runtime only"]
    cost["M2_executed_ops"] = O.executed_ops(p_m2); cost["M1_executed_ops"] = O.executed_ops(p_m1)
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = "unknown"
    import onnxruntime
    cost["environment"] = {"cpu": cpu, "torch": torch.__version__, "onnxruntime": onnxruntime.__version__,
                           "python": sys.version.split()[0]}
    with open(f"{out}/cost.json", "w") as f:
        json.dump(cost, f, indent=1)

    # -------- stage 5: tables and figures
    m2j = [json.load(open(f"{out}/stage3_m2_s{s}_{o}.json")) for s in seeds for o in outers]
    show = ["accuracy", "balanced_accuracy", "low_level_detection", "detect_5", "detect_10", "false_alarm", "f1",
            "selection_score"]
    tab = []
    for m, d in P.items():
        row = {"model": m}
        for k in show:
            mu, sd = ms(d, k); row[k] = f"{mu:.3f} ± {sd:.3f}"
        tab.append(row)
    pd.DataFrame(tab).to_csv(f"{out}/table_heldout.csv", index=False)
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for m, col in (("M0", "#888888"), ("M1", "#2370cd"), ("M2", "#d1495b")):
        mu, sd = ms(P[m], "balanced_accuracy"); t = np.array(times[m])
        q1, q3 = np.percentile(t, 25), np.percentile(t, 75); med = np.median(t)
        ax[0].errorbar(med, mu, xerr=[[med - q1], [q3 - med]], yerr=sd, fmt="o", color=col, capsize=4, label=m)
    ax[0].set_xlabel("latency, ms (median, IQR; batch 1, CPU)"); ax[0].set_ylabel("balanced accuracy (held-out)")
    ax[0].legend(frameon=False); ax[0].set_title("(a) accuracy vs. latency", fontsize=10)
    names = ["M0", "M1", "M1-shuffled", "M1-shuffled (matched epoch)", "M2"]; xs = np.arange(len(names)); w = 0.38
    lo = [ms(P[n], "low_level_detection") for n in names]; fa = [ms(P[n], "false_alarm") for n in names]
    ax[1].bar(xs - w / 2, [v[0] for v in lo], w, yerr=[v[1] for v in lo], color="#2370cd", capsize=3, label="low-level detection")
    ax[1].bar(xs + w / 2, [v[0] for v in fa], w, yerr=[v[1] for v in fa], color="#d1495b", capsize=3, label="false alarm")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(["M0", "M1", "M1-\nshuffled", "M1-shuffled\n(matched ep.)", "M2"], fontsize=8)
    ax[1].set_ylim(0, 1.05); ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].set_title("(b) ablation and quantization", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{out}/fig_item3.png", dpi=200); plt.close()

    summary_out = {"heldout_pooled": {m: {k: ms(d, k) for k in KEYS} for m, d in P.items()},
                   "m2_modes": [{"seed": j["seed"], "outer_fold": j["outer_fold"], "per_channel": j["per_channel"],
                                 "fallback_missed_tolerance": j["fallback_missed_tolerance"]} for j in m2j],
                   "fp32_onnx_check_max_abs_diff": max(j["fp32_onnx_vs_torch_max_abs_diff"] for j in m2j),
                   "fp32_onnx_all_predictions_equal": all(j["fp32_onnx_same_predictions"] for j in m2j),
                   "cost": cost, "quick_run": a.quick, "total_runtime_min": (time.time() - t_start) / 60}
    with open(f"{out}/summary_item3.json", "w") as f:
        json.dump(summary_out, f, indent=1)

    say("\n=== Held-out products, acquisitions 1-5 (mean ± std over seeds; acquisition 6 not used) ===")
    say(pd.DataFrame(tab).to_string(index=False))
    say("\n=== Cost (one session) ===")
    for m in paths:
        c = cost[m]
        say(f"{m}: {c['onnx_mb'] * 1000:.1f} KB, latency {c['latency_median_ms']:.4f} ms (IQR {c['latency_iqr_ms']:.4f}), "
            f"memory {c['peak_inference_memory_mb']:.1f} MB ({c['memory_above_runtime_mb']:+.1f} over runtime)")
    say(f"M2 executed ops: {cost['M2_executed_ops']}")
    say(f"FP32 ONNX vs PyTorch: max diff {summary_out['fp32_onnx_check_max_abs_diff']:.1e}, "
        f"same predictions: {summary_out['fp32_onnx_all_predictions_equal']}")
    say(f"M2 per-channel used in {sum(j['per_channel'] for j in m2j)}/{len(m2j)} folds")
    say(f"Done in {(time.time() - t_start) / 60:.1f} min. Everything is in {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="/content/drive/MyDrive/honey_item3")
    ap.add_argument("--quick", action="store_true", help="short check: seed 0, first outer fold, 3 epochs")
    main(ap.parse_args())
