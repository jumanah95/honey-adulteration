"""One benchmark process (run 3 times by run_item4.py, each in a new Python process).
In each process: 3 rounds; in each round every model is timed in turn (interleaved) at batch 1, 64 and 1024
(ONNX Runtime, CPU, 1 thread; 100 warm-up runs, then 1,000 timed runs at batch 1 and 64, 200 at batch 1024).
Timing covers only the run call, with the input already in memory."""
import json, sys, time
import numpy as np
import onnxruntime as ort
import pandas as pd

paths = json.load(open(sys.argv[1])); out = sys.argv[2]; proc = int(sys.argv[3])
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
sess = {m: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for m, p in paths.items()}
rows = []
for rnd in range(3):
    for bs, n in ((1, 1000), (64, 1000), (1024, 200)):
        x = np.random.default_rng(rnd).standard_normal((bs, 128)).astype(np.float32)
        for m, s in sess.items():
            name = s.get_inputs()[0].name
            for _ in range(100):
                s.run(None, {name: x})
            for _ in range(n):
                t0 = time.perf_counter(); s.run(None, {name: x})
                rows.append({"process": proc, "round": rnd, "batch": bs, "model": m,
                             "ms": (time.perf_counter() - t0) * 1000})
pd.DataFrame(rows).to_csv(out, index=False)
