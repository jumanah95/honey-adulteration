"""Item 2, Milestone 1, Step 3: dataset exploration for the Auckland HSI honey dataset.
Usage: python dataset_analysis.py --data adulteration_dataset_26_08_2021.csv --out results/"""
import argparse, itertools, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEEP = ["C10_MultiFloral", "C1_Clover", "C7_BorageField", "C7_Kamahi",
        "C7_Rewarewa", "C8_ManukaBlend", "C9_Manuka"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]  # ordinal blue, validated

def style(ax):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]: ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9); ax.yaxis.label.set_color(INK2); ax.xaxis.label.set_color(INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)

def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.data)
    bands = [c for c in df.columns if c.endswith("nm")]
    df = df.copy(); df["product"] = df["Brand"] + "_" + df["Class"]
    wl = np.array([float(c[:-2]) for c in bands])
    rep = []
    rep.append(f"Raw: {len(df)} spectra, {len(bands)} bands ({wl.min():.1f}-{wl.max():.1f} nm), "
               f"{df['product'].nunique()} products, {df['Brand'].nunique()} brands")
    rep.append(f"Missing values: {df.isna().sum().sum()}; exact duplicate spectra: {df.duplicated(subset=bands).sum()}; "
               f"value range: {df[bands].min().min():.3f}-{df[bands].max().max():.3f}")
    bad = df[(df.Concentration_Class > 0) & ((df.Concentration - df.Concentration_Class).abs() > 5)]
    rep.append(f"Label mismatches (|recorded - nominal| > 5): {len(bad)} rows in {sorted(bad['product'].unique())}")
    f = df[df["product"].isin(KEEP)]
    rep.append(f"Filtered (7 products with pure samples): {len(f)} spectra; pure {(f.Concentration_Class==0).sum()}, "
               f"adulterated {(f.Concentration_Class>0).sum()}")
    ct = pd.crosstab(f["product"], f["Concentration_Class"], margins=True, margins_name="Total")
    ct.to_csv(os.path.join(a.out, "counts_product_x_level.csv"))
    rec = f.groupby(["product", "Concentration_Class"])["Concentration"].agg(lambda x: ", ".join(f"{v:g}" for v in sorted(set(np.round(x, 2)))))
    rec.unstack().to_csv(os.path.join(a.out, "recorded_concentration.csv"))
    rep.append(f"Acquisitions per product-level group: {sorted(f.groupby(['product','Concentration_Class']).Acquisition.nunique().unique())}; "
               f"spectra per product-level-acquisition group: {sorted(f.groupby(['product','Concentration_Class','Acquisition']).size().unique())}")

    # Figures 1-2 use development acquisitions 1-5 only; acquisition 6 is the sealed test set.
    # (Counts and data-quality checks above describe the full filtered set.)
    f = f[f.Acquisition <= 5]
    # similarity: mean absolute difference between random spectrum pairs (seed 0):
    # 50 pairs per image, 20 per pair of acquisitions, 30 per pair of levels, 30 per pair of products
    rng = np.random.default_rng(0)
    def pairs(A, B, n, same=False):
        out = []
        for _ in range(n):
            i, j = rng.integers(len(A)), rng.integers(len(B))
            if same and i == j: continue
            out.append(np.abs(A[i] - B[j]).mean())
        return out
    w, ac, lv, pr = [], [], [], []
    for (p, c), g in f.groupby(["product", "Concentration_Class"]):
        acqs = sorted(g.Acquisition.unique())
        for q in acqs:
            gq = g[g.Acquisition == q]
            # one image = one mixture in one acquisition (25 segments); two-mixture groups are split by
            # recorded concentration, and groups whose mixtures share a recorded value are skipped
            for r, img in gq.groupby(gq.Concentration.round(2)):
                if len(img) == 25:
                    S = img[bands].values; w += pairs(S, S, 50, True)
        for x, y in itertools.combinations(acqs, 2):
            ac += pairs(g[g.Acquisition == x][bands].values, g[g.Acquisition == y][bands].values, 20)
    for p, g in f.groupby("product"):
        for x, y in itertools.combinations(sorted(g.Concentration_Class.unique()), 2):
            lv += pairs(g[g.Concentration_Class == x][bands].values, g[g.Concentration_Class == y][bands].values, 30)
    pure = f[f.Concentration_Class == 0]
    for x, y in itertools.combinations(KEEP, 2):
        pr += pairs(pure[pure["product"] == x][bands].values, pure[pure["product"] == y][bands].values, 30)
    sim = pd.DataFrame({"comparison": ["Same image\n(segments)", "Same product and level,\ndifferent acquisition",
                                       "Same product,\ndifferent level", "Different products\n(pure honey)"],
                        "mean_abs_diff": [np.mean(w), np.mean(ac), np.mean(lv), np.mean(pr)]})
    sim.to_csv(os.path.join(a.out, "similarity.csv"), index=False)
    for r in sim.itertuples(): rep.append(f"Mean |difference| - {r.comparison.replace(chr(10),' ')}: {r.mean_abs_diff:.4f}")

    # Figure 1: mean spectrum per nominal level (filtered set)
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    for k, lvl in enumerate([0, 5, 10, 25, 50]):
        m = f[f.Concentration_Class == lvl][bands].mean().values
        ax.plot(wl, m, color=RAMP[k], linewidth=2, label=f"{lvl}%")
    style(ax); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Mean reflectance")
    ax.legend(title="Syrup", frameon=False, fontsize=8, title_fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig1_mean_spectra.png")); plt.close(fig)

    # Figure 2: similarity bars (single series, values labeled)
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    bars = ax.bar(range(4), sim.mean_abs_diff, color="#257de0", width=0.55)
    for b, v in zip(bars, sim.mean_abs_diff):
        ax.text(b.get_x() + b.get_width()/2, v + 0.002, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(sim.comparison, fontsize=8)
    style(ax); ax.set_ylabel("Mean |difference|")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig2_similarity.png")); plt.close(fig)

    open(os.path.join(a.out, "dataset_report.txt"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep)); print(ct.to_string()); print(rec.unstack().to_string())

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--out", default="results")
    main(p.parse_args())
