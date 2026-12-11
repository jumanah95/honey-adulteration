"""Recreates the paper's result tables (Tables 2-6) and figures (Figures 2-5) from saved result files only.
No training and no access to the dataset: it reads results/honey_item4, results/honey_item3 and results/results_m0.

Usage (from the repository root):
  python code/make_paper_figures_tables.py --results results --out results/paper_figures
Outputs: table2_main.csv, table3_ablation.csv, table4_paired_differences.csv, table5_e1_per_product.csv,
         table6_dev_vs_test.csv, fig2_test.png, fig3_latency.png, fig4_error.png, fig5_m0_curves.png
Numbers are in percent (mean +- std over seeds 0-2, std with ddof=1), as in the paper.
Table 1 (dataset statistics) comes from results/milestone1/dataset_report.txt and counts_product_x_level.csv.
Figure 1 (M2 architecture) is a diagram, not a data figure, and is stored in paper/fig1_m2_arch.png."""
import argparse, os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["M0", "M1", "M1-shuffled", "M1-shuffled (matched epoch)", "M2"]
BLUE, RED, GRAY, LIGHT = "#2473cc", "#d1495b", "#888888", "#cccccc"


def ms(series):
    return f"{100 * series.mean():.1f} ± {100 * series.std(ddof=1):.1f}"


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def main(a):
    i4, i3 = f"{a.results}/honey_item4", f"{a.results}/honey_item3"
    os.makedirs(a.out, exist_ok=True)
    pooled = pd.read_csv(f"{i4}/test_pooled_per_seed.csv")
    ew = pd.read_csv(f"{i4}/test_equal_weight_per_seed.csv")
    diff = pd.read_csv(f"{i4}/test_paired_differences.csv")
    prod = pd.read_csv(f"{i4}/test_per_product_per_seed.csv")
    sizes = pd.read_csv(f"{i4}/onnx_sizes_21_folds.csv")
    bench = pd.read_csv(f"{i4}/bench_all.csv")
    bench["m"] = bench.model.str.split().str[0]
    b1 = bench[bench.batch == 1].groupby("m").ms.median()

    # Table 2: main results (test, acquisition 6)
    rows = []
    for m, size, lat in [("M0", sizes.M0_fp32_bytes, b1["M0"]), ("M1", sizes.M1_fp32_bytes, b1["M1"]),
                         ("M2", sizes.M2_int8_bytes, b1["M2"])]:
        p, e = pooled[pooled.model == m], ew[ew.model == m]
        rows.append({"model": m, "accuracy": ms(p.accuracy), "balanced_accuracy": ms(p.balanced_accuracy),
                     "f1": ms(p.f1), "low_level_detection": ms(p.low_level_detection),
                     "false_alarm": ms(p.false_alarm), "auc_pure_vs_5_10_equal_weight": ms(e.auc_pure_vs_low),
                     "params_detection_path": 49154,
                     "size_MB_min_max": f"{size.min() / 1e6:.3f}-{size.max() / 1e6:.3f}",
                     "latency_ms_batch1_median": f"{lat:.4f}"})
    pd.DataFrame(rows).to_csv(f"{a.out}/table2_main.csv", index=False)

    # Table 3: ablation (E4)
    rows = []
    for m in MODELS[1:4]:
        p, e = pooled[pooled.model == m], ew[ew.model == m]
        rows.append({"model": m, "low_level_detection": ms(p.low_level_detection), "detect_5": ms(p.detect_5),
                     "detect_10": ms(p.detect_10), "false_alarm": ms(p.false_alarm),
                     "balanced_accuracy": ms(p.balanced_accuracy), "auc_equal_weight": ms(e.auc_pure_vs_low)})
    pd.DataFrame(rows).to_csv(f"{a.out}/table3_ablation.csv", index=False)

    # Table 4: paired differences per seed (pp; values in the file are already in pp)
    rows = []
    for c, g in diff.groupby("comparison", sort=False):
        rows.append({"comparison": c, **{k: f"{g[k].mean():+.1f} ± {g[k].std(ddof=1):.1f}" for k in
                     ["low_level_detection", "false_alarm", "balanced_accuracy", "ew_auc_pure_vs_low",
                      "detect_5", "detect_10", "ew_detect_low_at_fa10"]}})
    pd.DataFrame(rows).to_csv(f"{a.out}/table4_paired_differences.csv", index=False)

    # Table 5: E1 (M1 - M0) per held-out product and seed (pp)
    p0 = prod[prod.model == "M0"].set_index(["product", "seed"])
    p1 = prod[prod.model == "M1"].set_index(["product", "seed"])
    t5 = (100 * (p1[["detect_5", "detect_10", "false_alarm"]] - p0[["detect_5", "detect_10", "false_alarm"]])).round(1)
    t5.reset_index().to_csv(f"{a.out}/table5_e1_per_product.csv", index=False)

    # Table 6: development (acquisitions 1-5) vs test (acquisition 6)
    rows = []
    for m in ["M0", "M1", "M2"]:
        d = pd.read_csv(f"{i3}/heldout_pooled_{m}.csv"); p = pooled[pooled.model == m]
        rows.append({"model": m, "low_level_dev": ms(d.low_level_detection), "low_level_test": ms(p.low_level_detection),
                     "false_alarm_dev": ms(d.false_alarm), "false_alarm_test": ms(p.false_alarm),
                     "balanced_accuracy_dev": ms(d.balanced_accuracy)})
    pd.DataFrame(rows).to_csv(f"{a.out}/table6_dev_vs_test.csv", index=False)

    # Figure 2: test results
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=200)
    labels = ["M0", "M1", "M1-\nshuffled", "M1-shuffled\n(matched ep.)", "M2"]
    x, w = np.arange(5), 0.38
    for ax, src, keys, names, title in [
            (axs[0], pooled, ["low_level_detection", "false_alarm"], ["low-level detection", "false alarm"],
             "(a) fixed threshold (argmax), pooled"),
            (axs[1], ew, ["auc_pure_vs_low", "detect_low_at_fa10"],
             ["ROC-AUC, pure vs. 5–10%", "low-level detection at 10% false alarm"],
             "(b) threshold-free, equal-weight over products")]:
        for k, (key, name, col) in enumerate(zip(keys, names, [BLUE, RED])):
            mu = [src[src.model == m][key].mean() for m in MODELS]
            sd = [src[src.model == m][key].std(ddof=1) for m in MODELS]
            ax.bar(x + (k - 0.5) * w, mu, w, yerr=sd, capsize=3, color=col, label=name)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1.3); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(title, fontsize=10); ax.legend(frameon=False, fontsize=8, loc="upper center"); style(ax)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig2_test.png"); plt.close(fig)

    # Figure 3: latency. (a) M0 and M2 vs M1 per process = ratio of median timings in that process
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2), dpi=200)
    for j, bs in enumerate([1, 64, 1024]):
        for m, col, off in [("M0", GRAY, -0.1), ("M2", RED, 0.1)]:
            r = []
            for _, g in bench[bench.batch == bs].groupby("process"):
                med = g.groupby("m").ms.median(); r.append(100 * (med[m] / med["M1"] - 1))
            axs[0].scatter([j + off] * len(r), r, color=col, s=18, label=m if j == 0 else None)
    axs[0].axhline(0, color="black", lw=0.8); axs[0].axhline(-20, color=BLUE, lw=1, ls="--", label="H2 target (−20%)")
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels(["batch 1", "batch 64", "batch 1024"])
    axs[0].set_ylabel("latency vs. M1 (%)"); axs[0].set_title("(a) relative latency (3 processes)", fontsize=10)
    axs[0].legend(frameon=False, fontsize=8); style(axs[0])
    names = ["Identity", "M0", "M1", "M2"]
    axs[1].bar(range(4), [1000 * b1[n] for n in names], color=[LIGHT, GRAY, BLUE, RED])
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["Identity\n(empty graph)", "M0", "M1", "M2"])
    axs[1].set_ylabel("median latency, µs (batch 1)"); axs[1].set_title("(b) batch-1 latency and overhead floor", fontsize=10)
    style(axs[1]); fig.tight_layout(); fig.savefig(f"{a.out}/fig3_latency.png"); plt.close(fig)

    # Figure 4: error analysis per held-out product (test, mean over seeds)
    keys = ["false_alarm", "detect_5", "detect_10", "auc_pure_vs_low"]
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.6), dpi=200, sharey=True)
    for ax, m in zip(axs, ["M0", "M1", "M2"]):
        t = prod[prod.model == m].groupby("product")[keys].mean()
        im = ax.imshow(t.values, cmap="Blues", vmin=0, vmax=1)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.values[i, j]
                ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if (not np.isnan(v) and v > 0.6) else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels(["FA", "Det 5%", "Det 10%", "AUC"], fontsize=8)
        ax.set_yticks(range(t.shape[0])); ax.set_yticklabels([p.replace("_", " ") for p in t.index], fontsize=8)
        ax.set_title(m, fontsize=10)
    fig.colorbar(im, ax=axs, fraction=0.02); fig.savefig(f"{a.out}/fig4_error.png", bbox_inches="tight"); plt.close(fig)

    # Figure 5: M0 training and inner-validation loss (made by train_m0.py; copied here)
    shutil.copy(f"{a.results}/results_m0/fig_m0_loss_curves.png", f"{a.out}/fig5_m0_curves.png")
    for f in sorted(os.listdir(a.out)):
        print(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/paper_figures")
    main(ap.parse_args())
