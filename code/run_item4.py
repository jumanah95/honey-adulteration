"""Item 4: final evaluation on acquisition 6 (opened once), error analysis, threshold-free analysis,
calibration-range check and a repeated efficiency benchmark. No model selection happens here.

Stages
  0. Freeze the protocol: write the fixed epochs, lambdas and PTQ modes, and the SHA-256 of every model file,
     BEFORE acquisition 6 is read (protocol_frozen.json).
  1. Pre-test checks on acquisitions 1-5 only: the saved models must reproduce the saved development results
     (M0/M1 metrics, M2 predictions); the 21 M1-shuffled final models (not saved in Item 3) are rebuilt from their
     recorded epochs and must reproduce the saved development predictions exactly. Stops if any check fails.
  2. Acquisition 6 (final test), opened once: logits of M0, M1, M1-shuffled (selected and matched epoch) and M2
     for every seed and outer fold; also development logits (acquisitions 1-5). Saved to logits_*.npz. A rerun reuses
     the saved logits and never re-reads acquisition 6 spectra.
  3. Metrics: pooled per seed (proposal rule), equal-weight product average, detection at 5% without BorageField,
     per-product results, paired differences E1-E4, ROC-AUC (pure vs. 5-10%, and pure vs. all adulterated),
     detection at a fixed false-alarm rate, confusion counts per product and level.
  4. ONNX file sizes for all 21 folds (M0 FP32, M1 FP32, M2 INT8).
  5. Calibration-range check: share of activations outside the training (calibration) range, per product.
  6. Repeated benchmark: 3 separate processes; per process 3 interleaved rounds; 3 model pairs (one per seed);
     an empty (Identity) graph as the overhead floor; batch 1, 64 and 1024; operator profiling; CPU flags.

Usage (Colab):  python run_item4.py --data "<csv>" --item3 /content/drive/MyDrive/honey_item3 \
                                    --out /content/drive/MyDrive/honey_item4
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.splits import KEEP
from src.metrics import evaluate
from train_m0 import SEEDS, standardize, TorchBackend
from train_m1 import M1Backend
from retrain_m1_final import FULL_RUN as M1_RUN
from run_item3 import Data, Onnx, M0_EPOCHS, M0_EXPECTED

MODELS = ["M0", "M1", "M1-shuffled", "M1-shuffled (matched epoch)", "M2"]
KEYS = ["accuracy", "balanced_accuracy", "f1", "false_alarm", "detect_5", "detect_10", "detect_25", "detect_50",
        "low_level_detection", "selection_score"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def auc(pos, neg):
    """ROC-AUC = P(score of a positive > score of a negative), ties count 1/2."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    s = np.concatenate([pos, neg]); r = pd.Series(s).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main(a):
    t0 = time.time(); out = a.out; i3 = a.item3; mdir = f"{i3}/models"; os.makedirs(out, exist_ok=True)
    log = open(f"{out}/log.txt", "a")

    def say(m):
        print(m); log.write(m + "\n"); log.flush()

    D = Data(a.data); b0, b1 = TorchBackend(), M1Backend(); torch = b1.torch; O = Onnx(torch)
    seeds, outers = SEEDS, KEEP
    k_of = lambda s, o: s * len(KEEP) + KEEP.index(o)
    sh_rec = {(int(r.seed), r.outer_fold, r.variant): int(r.epoch)
              for f in sorted(glob.glob(f"{i3}/stage2_shuffled_s*_*.csv")) for r in pd.read_csv(f).itertuples()}
    m2_mode = {(s, o): json.load(open(f"{i3}/stage3_m2_s{s}_{o}.json"))["per_channel"] for s in seeds for o in outers}

    # ---------------- stage 0: freeze the protocol before acquisition 6 is read
    fz = f"{out}/protocol_frozen.json"
    if not os.path.exists(fz):
        proto = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "threshold": "argmax (fixed)",
                 "metrics": KEYS, "pooling": "pooled over all held-out spectra per seed; mean ± std over seeds 0-2",
                 "robustness": ["equal-weight product average", "detection at 5% without C7_BorageField"],
                 "folds": []}
        for s in seeds:
            for o in outers:
                lam, ep = M1_RUN[s][KEEP.index(o)][:2]
                proto["folds"].append({
                    "seed": s, "outer_fold": o, "m0_epoch": M0_EPOCHS[k_of(s, o)], "m1_lambda": lam, "m1_epoch": ep,
                    "shuffled_epoch_selected": sh_rec[(s, o, "selected")],
                    "shuffled_epoch_matched": sh_rec[(s, o, "matched")],
                    "m2_per_channel": m2_mode[(s, o)],
                    "sha256": {"m0": sha(f"{mdir}/m0_s{s}_{o}.pt"), "m1": sha(f"{mdir}/m1_s{s}_{o}.pt"),
                               "m2": sha(f"{mdir}/m2_int8_s{s}_{o}.onnx")}})
        json.dump(proto, open(fz, "w"), indent=1)
        say(f"Stage 0: protocol frozen ({fz})")
    proto = json.load(open(fz))
    for f in proto["folds"]:                           # the models used must be the frozen ones
        s, o = f["seed"], f["outer_fold"]
        assert sha(f"{mdir}/m0_s{s}_{o}.pt") == f["sha256"]["m0"] and sha(f"{mdir}/m1_s{s}_{o}.pt") == f["sha256"]["m1"] \
            and sha(f"{mdir}/m2_int8_s{s}_{o}.onnx") == f["sha256"]["m2"], f"model file changed: {s} {o}"

    def load_m0(s, o):
        m = b0.CNN1D(); m.load_state_dict(torch.load(f"{mdir}/m0_s{s}_{o}.pt")); return m.eval()

    def load_m1(s, o):
        m = b1.M1(); m.load_state_dict(torch.load(f"{mdir}/m1_s{s}_{o}.pt")); return m.eval()

    def sh_path(s, o, v):
        return f"{out}/models/m1_shuffled_{v}_s{s}_{o}.pt"

    # ---------------- stage 1: pre-test checks on acquisitions 1-5 only
    os.makedirs(f"{out}/models", exist_ok=True)
    r1 = pd.read_csv(f"{i3}/stage1_rebuild.csv"); checks = []
    for s in seeds:
        r_sh = D.shuffled_targets(s)
        for o in outers:
            tr, dv = D.get(o, "-", "final_train"), D.get(o, "-", "dev_eval")
            Xtr, Xdv = standardize(D.X[tr], D.X[dv]); y, c = D.y[dv], D.c[dv]
            for name, m in (("M0", load_m0(s, o)), ("M1", load_m1(s, o))):
                met = evaluate(y, (b0 if name == "M0" else b1).logits(m, Xdv).argmax(1), c)
                ref = r1[(r1.model == name) & (r1.seed == s) & (r1.outer_fold == o)].iloc[0]
                checks.append((name, s, o, abs(met["low_level_detection"] - ref.low_level_detection) < 1e-9
                               and abs(met["false_alarm"] - ref.false_alarm) < 1e-9))
            p2 = O.logits(f"{mdir}/m2_int8_s{s}_{o}.onnx", Xdv).argmax(1)
            checks.append(("M2", s, o, bool((p2 == np.load(f"{i3}/pred_m2_s{s}_{o}.npy")).all())))
            lam = M1_RUN[s][KEEP.index(o)][0]
            for v in ("selected", "matched"):
                if not os.path.exists(sh_path(s, o, v)):
                    m = b1.new_model(s); b1.fit(m, Xtr, D.y[tr], r_sh[tr], lam, sh_rec[(s, o, v)], s)
                    b1.save(m, sh_path(s, o, v))
                m = b1.M1(); m.load_state_dict(torch.load(sh_path(s, o, v))); m.eval()
                p = b1.logits(m, Xdv).argmax(1)
                checks.append((f"M1-shuffled {v}", s, o, bool((p == np.load(f"{i3}/pred_shuffled_{v}_s{s}_{o}.npy")).all())))
    ck = pd.DataFrame(checks, columns=["model", "seed", "outer_fold", "reproduced"])
    ck.to_csv(f"{out}/stage1_pretest_checks.csv", index=False)
    say(f"Stage 1: pre-test checks reproduced: {int(ck.reproduced.sum())}/{len(ck)}")
    if not ck.reproduced.all():
        say("STOP: a check failed; acquisition 6 was NOT opened."); print(ck[~ck.reproduced]); return

    # ---------------- stage 2: acquisition 6, opened once (logits saved; reruns reuse them)
    lg = f"{out}/logits_test_and_dev.npz"
    if not os.path.exists(lg):
        say("Stage 2: opening acquisition 6 (final test) - once")
        store = {}
        for s in seeds:
            for o in outers:
                tr, dv, te = D.get(o, "-", "final_train"), D.get(o, "-", "dev_eval"), D.idx[(o, "-", "final_test")]
                assert (D.acq[te] == 6).all() and (D.product[te] == o).all()
                Xtr, Xdv, Xte = standardize(D.X[tr], D.X[dv], D.X[te])
                nets = {"M0": (b0, load_m0(s, o)), "M1": (b1, load_m1(s, o))}
                for v, nm in (("selected", "M1-shuffled"), ("matched", "M1-shuffled (matched epoch)")):
                    m = b1.M1(); m.load_state_dict(torch.load(sh_path(s, o, v))); nets[nm] = (b1, m.eval())
                for split, X, idx in (("test", Xte, te), ("dev", Xdv, dv)):
                    store[f"idx|{split}|{s}|{o}"] = idx
                    for nm, (b, m) in nets.items():
                        store[f"{nm}|{split}|{s}|{o}"] = b.logits(m, X)
                    store[f"M2|{split}|{s}|{o}"] = O.logits(f"{mdir}/m2_int8_s{s}_{o}.onnx", X)
        np.savez_compressed(lg, **store)
        open(f"{out}/test_opened.txt", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    L = dict(np.load(lg))
    say(f"Stage 2: logits ready (acquisition 6 opened at {open(f'{out}/test_opened.txt').read().strip()})")

    # ---------------- stage 3: metrics
    for split in ("test", "dev"):
        rows, prod_rows, conf = [], [], []
        for nm in MODELS:
            for s in seeds:
                Y, P, C, PR = [], [], [], []
                for o in outers:
                    idx = L[f"idx|{split}|{s}|{o}"]; lo = L[f"{nm}|{split}|{s}|{o}"]
                    y, c, p = D.y[idx], D.c[idx], lo.argmax(1); score = lo[:, 1] - lo[:, 0]
                    Y.append(y); P.append(p); C.append(c); PR.append(np.full(len(y), o))
                    pure_sc = score[y == 0]
                    thr = np.quantile(pure_sc, 0.9)          # threshold giving about 10% false alarm on this product
                    prod_rows.append({"model": nm, "seed": s, "product": o, **evaluate(y, p, c),
                                      "auc_pure_vs_low": auc(score[(c == 5) | (c == 10)], pure_sc),
                                      "auc_pure_vs_all": auc(score[y == 1], pure_sc),
                                      "detect_low_at_fa10": float((score[(c == 5) | (c == 10)] > thr).mean())})
                    for lvl in (0, 5, 10, 25, 50):
                        mm = c == lvl
                        if mm.any():
                            conf.append({"model": nm, "seed": s, "product": o, "level": lvl, "n": int(mm.sum()),
                                         "predicted_adulterated": int((p[mm] == 1).sum())})
                Y, P, C, PR = map(np.concatenate, (Y, P, C, PR))
                pooled = evaluate(Y, P, C)
                nb = PR != "C7_BorageField"
                pooled["detect_5_without_borage"] = float((P[nb & (C == 5)] == 1).mean())
                rows.append({"model": nm, "seed": s, **pooled})
        res = pd.DataFrame(rows); pp = pd.DataFrame(prod_rows)
        ew = pp.groupby(["model", "seed"])[["low_level_detection", "false_alarm", "balanced_accuracy",
                                            "auc_pure_vs_low", "auc_pure_vs_all", "detect_low_at_fa10"]].mean().reset_index()
        res.to_csv(f"{out}/{split}_pooled_per_seed.csv", index=False)
        pp.to_csv(f"{out}/{split}_per_product_per_seed.csv", index=False)
        ew.to_csv(f"{out}/{split}_equal_weight_per_seed.csv", index=False)
        pd.DataFrame(conf).to_csv(f"{out}/{split}_confusion_counts.csv", index=False)
        diffs = []
        for name, x, z in (("E1: M1 - M0", "M1", "M0"), ("E2: M2 - M1", "M2", "M1"), ("E3: M2 - M0", "M2", "M0"),
                           ("E4: M1 - M1-shuffled", "M1", "M1-shuffled"),
                           ("E4 matched: M1 - M1-shuffled (matched epoch)", "M1", "M1-shuffled (matched epoch)")):
            for s in seeds:
                A = res[(res.model == x) & (res.seed == s)].iloc[0]; B = res[(res.model == z) & (res.seed == s)].iloc[0]
                Ae = ew[(ew.model == x) & (ew.seed == s)].iloc[0]; Be = ew[(ew.model == z) & (ew.seed == s)].iloc[0]
                diffs.append({"comparison": name, "seed": s,
                              **{k: (A[k] - B[k]) * 100 for k in KEYS + ["detect_5_without_borage"]},
                              **{f"ew_{k}": (Ae[k] - Be[k]) * 100 for k in ("low_level_detection", "false_alarm",
                                                                         "auc_pure_vs_low", "detect_low_at_fa10")}})
        pd.DataFrame(diffs).to_csv(f"{out}/{split}_paired_differences.csv", index=False)
        summ = res.groupby("model")[KEYS + ["detect_5_without_borage"]].agg(["mean", "std"])
        summ.to_csv(f"{out}/{split}_summary.csv")
        say(f"Stage 3 ({split}):\n" + res.groupby("model")[["balanced_accuracy", "low_level_detection",
                                                             "false_alarm"]].agg(["mean", "std"]).round(3).to_string())

    # ---------------- stage 4: ONNX sizes for all 21 folds
    rows = []; tmp = f"{out}/models/tmp_m0.onnx"
    for s in seeds:
        for o in outers:
            O.export(load_m0(s, o), tmp)
            rows.append({"seed": s, "outer_fold": o, "M0_fp32_bytes": os.path.getsize(tmp),
                         "M1_fp32_bytes": os.path.getsize(f"{mdir}/m1_fp32_s{s}_{o}.onnx"),
                         "M2_int8_bytes": os.path.getsize(f"{mdir}/m2_int8_s{s}_{o}.onnx"),
                         "M2_mode": "per-channel" if m2_mode[(s, o)] else "per-tensor"})
    os.remove(tmp); sz = pd.DataFrame(rows); sz.to_csv(f"{out}/onnx_sizes_21_folds.csv", index=False)
    say("Stage 4: sizes (bytes)\n" + sz.groupby("M2_mode")[["M0_fp32_bytes", "M1_fp32_bytes", "M2_int8_bytes"]]
        .agg(["min", "max"]).to_string())

    # ---------------- stage 5: calibration-range check (FP32 activations of the detection path)
    def acts(m, X):
        with torch.no_grad():
            x = torch.tensor(X); c1 = m.conv(x.unsqueeze(1)); t1 = torch.tanh(c1); p1 = m.pool(t1).flatten(1)
            f1 = m.fc(p1); t2 = torch.tanh(f1); o2 = m.out(t2)
        return {"conv": c1, "tanh1": t1, "fc": f1, "tanh2": t2, "logits": o2}
    rows = []
    for s in seeds:
        for o in outers:
            tr, dv, te = D.get(o, "-", "final_train"), D.get(o, "-", "dev_eval"), D.idx[(o, "-", "final_test")]
            Xtr, Xdv, Xte = standardize(D.X[tr], D.X[dv], D.X[te]); m = load_m1(s, o)
            cal = acts(m, Xtr)
            for split, X in (("dev", Xdv), ("test", Xte)):
                h = acts(m, X)
                for k in cal:
                    lo, hi = float(cal[k].min()), float(cal[k].max()); v = h[k].numpy()
                    rows.append({"seed": s, "product": o, "split": split, "tensor": k,
                                 "share_outside_calibration_range": float(((v < lo) | (v > hi)).mean())})
    pd.DataFrame(rows).to_csv(f"{out}/calibration_range_check.csv", index=False)
    say("Stage 5: calibration-range check saved")

    # ---------------- stage 6: repeated benchmark in 3 separate processes
    pairs = [(0, KEEP[0]), (1, KEEP[3]), (2, KEEP[6])]
    paths = {}
    import onnx
    from onnx import helper, TensorProto
    ident = f"{out}/models/identity.onnx"
    g = helper.make_graph([helper.make_node("Identity", ["x"], ["logits"])], "identity",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 128])],
                          [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 128])])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), ident)
    paths["Identity"] = ident
    for s, o in pairs:
        p0 = f"{out}/models/bench_m0_s{s}_{o}.onnx"; O.export(load_m0(s, o), p0)
        paths[f"M0 s{s} {o}"] = p0
        paths[f"M1 s{s} {o}"] = f"{mdir}/m1_fp32_s{s}_{o}.onnx"
        paths[f"M2 s{s} {o}"] = f"{mdir}/m2_int8_s{s}_{o}.onnx"
    json.dump(paths, open(f"{out}/bench_paths.json", "w"))
    child = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_child.py")
    for proc in range(3):
        f = f"{out}/bench_process{proc}.csv"
        if not os.path.exists(f):
            subprocess.run([sys.executable, child, f"{out}/bench_paths.json", f, str(proc)], check=True)
    bench = pd.concat([pd.read_csv(f"{out}/bench_process{p}.csv") for p in range(3)])
    bench.to_csv(f"{out}/bench_all.csv", index=False)
    say("Stage 6: latency medians (ms) per process\n" +
        bench.groupby(["model", "batch", "process"]).ms.median().unstack().round(4).to_string())
    # operator profile (batch 1 and 1024) for one pair
    prof = []
    for nm in ("M1 s0 " + KEEP[0], "M2 s0 " + KEEP[0]):
        for bs in (1, 1024):
            sess = O.session(paths[nm], profile=True); n = sess.get_inputs()[0].name
            x = np.random.default_rng(0).standard_normal((bs, 128)).astype(np.float32)
            for _ in range(200):
                sess.run(None, {n: x})
            pf = sess.end_profiling(); ev = json.load(open(pf)); os.remove(pf)
            for e in ev:
                if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
                    prof.append({"model": nm, "batch": bs, "op": e["args"].get("op_name"), "us": e["dur"]})
    pr = pd.DataFrame(prof)
    pr.groupby(["model", "batch", "op"]).us.agg(["median", "count"]).to_csv(f"{out}/operator_profile.csv")
    flags = next((l for l in open("/proc/cpuinfo") if l.startswith("flags")), "")
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
    import onnxruntime
    env = {"cpu": cpu, "avx2": " avx2 " in flags, "avx512f": "avx512f" in flags, "avx512_vnni": "avx512_vnni" in flags,
           "avx_vnni": " avx_vnni " in flags, "torch": torch.__version__, "onnxruntime": onnxruntime.__version__,
           "python": sys.version.split()[0], "total_runtime_min": (time.time() - t0) / 60}
    json.dump(env, open(f"{out}/environment.json", "w"), indent=1)
    say(f"Done: {json.dumps(env)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--item3", default="/content/drive/MyDrive/honey_item3")
    ap.add_argument("--out", default="/content/drive/MyDrive/honey_item4")
    main(ap.parse_args())
