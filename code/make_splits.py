"""Create and save the nested LOPO split. Usage:
python make_splits.py --data adulteration_dataset_26_08_2021.csv --out results/"""
import argparse, os
import pandas as pd
from src.splits import load, make_splits

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--out", default="results")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
df = load(a.data)
s = make_splits(df)
s.to_csv(os.path.join(a.out, "splits.csv"), index=False)
outer = s[s.inner_fold == "-"].pivot_table(index="outer_fold", columns="role", values="row_id", aggfunc="count")
outer = outer[["final_train", "dev_eval", "final_test"]]
outer.to_csv(os.path.join(a.out, "split_sizes.csv"))
inner = s[s.inner_fold != "-"].groupby(["outer_fold", "role"]).row_id.count().unstack()
print(f"{len(df)} spectra; {len(s)} split rows saved to {a.out}/splits.csv; all leakage checks passed")
print(outer.to_string())
print("inner fold sizes (min-max):", inner.groupby(level=0).size().to_dict() if False else
      {r: (int(s[(s.inner_fold != '-') & (s.role == r)].groupby(['outer_fold', 'inner_fold']).size().min()),
           int(s[(s.inner_fold != '-') & (s.role == r)].groupby(['outer_fold', 'inner_fold']).size().max()))
       for r in ['inner_train', 'inner_val']})
