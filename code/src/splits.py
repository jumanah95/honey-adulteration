"""Nested Leave-One-Product-Out splits for the Auckland HSI honey dataset.

Groups are honey products (brand + honey type). Acquisition 6 is the final test
and is never used for training or model selection. No randomness is involved:
the split is fully determined by product and acquisition, so it is identical
on every run. (Random seeds 0, 1, 2 are used only for model initialisation.)
"""
import pandas as pd

KEEP = ["C10_MultiFloral", "C1_Clover", "C7_BorageField", "C7_Kamahi",
        "C7_Rewarewa", "C8_ManukaBlend", "C9_Manuka"]
DEV_ACQ = [1, 2, 3, 4, 5]   # development acquisitions
TEST_ACQ = [6]              # final test acquisition (sealed)


def load(csv_path):
    """Load the CSV, keep the 7 products with pure samples, add IDs and labels."""
    df = pd.read_csv(csv_path).copy()
    df = df.reset_index().rename(columns={"index": "row_id"})   # row_id = row in the original CSV
    df["product"] = df["Brand"] + "_" + df["Class"]
    df = df[df["product"].isin(KEEP)].copy()
    df["label"] = (df["Concentration_Class"] > 0).astype(int)  # 1 = adulterated
    return df


def make_splits(df):
    """Return one row per (sample, outer fold, inner fold) with its role."""
    rows = []
    for held in KEEP:                                   # outer fold
        dev = [p for p in KEEP if p != held]
        for p in dev:                                   # final retraining set
            rows.append((held, "-", "final_train", p, DEV_ACQ))
        rows.append((held, "-", "dev_eval", held, DEV_ACQ))   # exploratory only
        rows.append((held, "-", "final_test", held, TEST_ACQ))
        for inner in dev:                               # inner folds for selection
            for p in dev:
                role = "inner_val" if p == inner else "inner_train"
                rows.append((held, inner, role, p, DEV_ACQ))
    out = []
    for held, inner, role, prod, acqs in rows:
        sel = df[(df["product"] == prod) & (df["Acquisition"].isin(acqs))]
        out.append(pd.DataFrame({"row_id": sel["row_id"].values, "outer_fold": held,
                                 "inner_fold": inner, "role": role}))
    s = pd.concat(out, ignore_index=True)
    check(df, s)
    return s


def check(df, s):
    """Assertions that guard against leakage."""
    info = df.set_index("row_id")[["product", "Acquisition"]]
    s = s.join(info, on="row_id")
    # 1. acquisition 6 appears only as final_test
    assert set(s[s.Acquisition == 6].role) == {"final_test"}
    for held, g in s.groupby("outer_fold"):
        # 2. the held-out product never appears in training or selection
        assert set(g[g["product"] == held].role) <= {"dev_eval", "final_test"}
        # 3. within each inner fold, training and validation products differ
        for inner, h in g[g.inner_fold != "-"].groupby("inner_fold"):
            tr = set(h[h.role == "inner_train"]["product"]); va = set(h[h.role == "inner_val"]["product"])
            assert va == {inner} and not (tr & va) and held not in tr | va
        # 4. no row is both training and test in the same outer fold
        trn = set(g[g.role == "final_train"].row_id); tst = set(g[g.role.isin(["dev_eval", "final_test"])].row_id)
        assert not (trn & tst)
        # 5. inside every inner fold, training, validation and test share no row ID
        test_ids = set(g[g.role == "final_test"].row_id)
        for inner, h in g[g.inner_fold != "-"].groupby("inner_fold"):
            tr = set(h[h.role == "inner_train"].row_id); va = set(h[h.role == "inner_val"].row_id)
            assert not (tr & va) and not (tr & test_ids) and not (va & test_ids)
    return True
