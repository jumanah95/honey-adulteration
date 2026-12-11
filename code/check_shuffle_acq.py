"""Transparency check for the E4 ablation (M1-shuffled).
The original code took each product's list of recorded concentrations from all acquisitions (labels only;
no spectra of acquisition 6 were read). The revised code uses acquisitions 1-5 only. This script checks that
(1) each product's list of values is the same in acquisitions 1-5 as in all acquisitions, and
(2) the shuffled targets of the old and new code are identical on every row of acquisitions 1-5.
Only the Concentration, product, label and Acquisition columns are compared; no model is trained or evaluated."""
import sys, numpy as np
from run_item3 import Data

D = Data(sys.argv[1])
ok_lists = True
for p in sorted(set(D.product)):
    m = (D.product == p) & (D.y == 1)
    a, b = sorted(float(v) for v in set(D.rec[m & (D.acq <= 5)])), sorted(float(v) for v in set(D.rec[m]))
    ok_lists &= a == b
    print(f"{p}: acquisitions 1-5 {a} | all acquisitions {b} | {'same' if a == b else 'DIFFERENT'}")

def old_targets(seed):                      # the original code, unchanged
    r = D.r.copy()
    for k, p in enumerate(sorted(set(D.product))):
        m = (D.product == p) & (D.y == 1)
        vals = np.array(sorted(set(D.rec[m])))
        if len(vals) < 2:
            continue
        rng = np.random.default_rng(1000 * seed + k)
        while True:
            perm = rng.permutation(len(vals))
            if not (perm == np.arange(len(vals))).any():
                break
        mapping = dict(zip(vals, vals[perm]))
        r[m] = np.array([mapping[v] for v in D.rec[m]], dtype=np.float32) / 100
    return r

dev = D.acq <= 5
for seed in (0, 1, 2):
    same = np.array_equal(old_targets(seed)[dev], D.shuffled_targets(seed)[dev])
    print(f"seed {seed}: shuffled targets on acquisitions 1-5 identical (old vs new code): {same}")
print("lists identical in all products:", ok_lists)
