# Does Multi-Task Learning Help a Tiny 1D-CNN Detect Low-Level Honey Adulteration on Unseen Products, and Does INT8 Quantization Make It Cheaper?

CS4085 Deep Learning, Fall 2026, Effat University. Supervisor: Dr Naila Marir, Effat College of Engineering.
Team: Aseel Bajaber (S21207535), Jumanah AlNahdi (S21207511).
The final research paper and research poster were submitted separately through Blackboard.

## 1. What the project does

We detect sugar-syrup adulteration in honey from hyperspectral spectra (128 bands), focusing on low syrup levels (5% and 10%) in honey products that the model has never seen. We compare three models:

| Model | Description |
|---|---|
| **M0** | Small 1D-CNN baseline: Conv1d (20 kernels, size 15) + tanh → MaxPool (3) → FC (64) + tanh → FC (2). 49,154 parameters. |
| **M1** | M0 plus an auxiliary concentration-regression head, Linear(64→1), used only during training (multi-task learning). λ ∈ {0.1, 0.5, 1.0}. |
| **M2** | M1's detection path quantized to INT8 with ONNX Runtime static post-training quantization (QDQ; QUInt8 activations, QInt8 weights, MinMax calibration on training data). |

Hypotheses: **H1**, M1 improves low-level detection on unseen products while limiting the increase in false alarms; **H2**, M2 reduces file size and latency while preserving useful detection performance. Neither full hypothesis was supported; M2 achieved the file-size target.

Evaluation: nested leave-one-product-out (7 outer folds, 6 inner folds each), seeds 0, 1 and 2. Acquisitions 1–5 are development data. Acquisition 6 is the final test set, evaluated on 2026-12-11 16:46:16 (`results/honey_item4/test_opened.txt`), after the model and evaluation protocol were frozen (`results/honey_item4/protocol_frozen.json`).

## 2. Dataset

The dataset is public (CC BY 4.0) and is **not** stored in this repository.

Phillips, T., Coleman, B., Takano, S., & Abdulla, W. (2021). *Hyperspectral Imaging adulterated honey dataset*. University of Auckland. https://doi.org/10.17608/k6.auckland.16441686

Download `adulteration_dataset_26_08_2021.csv` and put it in `data/`:

```
data/adulteration_dataset_26_08_2021.csv
```

We keep the 7 products with pure-honey samples (5,700 spectra): C10_MultiFloral, C1_Clover, C7_BorageField, C7_Kamahi, C7_Rewarewa, C8_ManukaBlend, C9_Manuka.

## 3. Repository layout

```
code/                     all scripts (run them from the repository root)
  src/splits.py           nested LOPO split definition (no random component)
  src/model_m0.py         M0 architecture
  src/metrics.py          detection, false alarm, balanced accuracy, F1
  dataset_analysis.py     data checks, statistics, Figures 1-2 of Milestone 1
  make_splits.py          builds and checks the split -> splits.csv
  make_split_audit.py     reconstructs image IDs and audits the split
  profile_m0.py           parameters and MACs of M0 (torchinfo)
  fig_m0_arch.py          M0 architecture diagram
  train_m0.py             M0: inner-fold epoch selection, final training, development results
  train_m1.py             M1: inner-fold (lambda, epoch) selection, final training
  retrain_m1_final.py     rebuilds the 21 final M1 models from the selected (lambda, epoch)
  pilot_m1.py             seed-0 pilot (class-weighted loss, smoothed checkpoint selection)
  run_item3.py            rebuild M0/M1, E4 ablation (M1-shuffled), M2 (INT8 PTQ), cost
  check_shuffle_acq.py    transparency check for the shuffled targets
  item3_extra_tables.py   extra development tables from saved predictions
  run_item4.py            frozen protocol, test evaluation (acquisition 6), sizes, benchmark
  bench_child.py          one benchmark process (called by run_item4.py)
  make_paper_figures_tables.py   recreates paper Tables 2-6 and Figures 2-5 from saved results
configs/experiment_config.json   seeds, hyper-parameters, selected epochs and lambdas, PTQ and benchmark settings
results/
  milestone1/             dataset report, counts, split (splits.csv), split audit
  results_m0/             M0 curves, selected epochs, development results, summary
  results_m1/             M1 development results
  honey_item3/            development results of M0, M1, M1-shuffled, M2; cost; predictions
  honey_item4/            test results, paired differences, per-product results, sizes,
                          benchmark timings, operator profile, frozen protocol, environment, logits
  paper_figures/          tables and figures used in the paper
HoneySense_Demo.html      standalone browser-based research demo
README.md                 project documentation
requirements.txt          Python dependencies
```

Model weights (`.pt`, `.onnx`) are not stored; the scripts recreate them. Their SHA-256 hashes are in `results/honey_item4/protocol_frozen.json`.

## 4. Install

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
```

Recorded versions: Python 3.13.18, torch 2.14.1+cpu, onnxruntime 1.32.0, torchinfo 1.8.0. pandas 3.0, NumPy 2.5 and Matplotlib 3.11 were recorded at major/minor level only; onnx, onnxscript and scikit-learn versions were not recorded.

## 5. Train and evaluate (full pipeline, in this order)

Run every command from the repository root. Use a **new output directory** (change `RUN` if it already exists) for a full rerun so existing result files and frozen model hashes are not reused or overwritten. The repository ships saved results but not model weights; reusing the original output directory can cause the scripts to skip model reconstruction.

```bash
DATA=data/adulteration_dataset_26_08_2021.csv
RUN=reproduced_run

# 1. Data preparation and split
python code/dataset_analysis.py  --data $DATA --out "$RUN"/milestone1
python code/make_splits.py       --data $DATA --out "$RUN"/milestone1
python code/make_split_audit.py  --data $DATA --out "$RUN"/milestone1/split_audit

# 2. M0 and M1 (training, model selection on inner folds, development results)
python code/train_m0.py          --data $DATA --out "$RUN"/results_m0     # add --quick for a 2-minute check
python code/train_m1.py          --data $DATA --out "$RUN"/results_m1     # add --quick for a short check
python code/retrain_m1_final.py  --data $DATA --out "$RUN"/results_m1     # rebuilds final M1 models, checks results

# 3. Ablation (M1-shuffled), M2 (INT8 PTQ) and cost, development data only
python code/run_item3.py         --data $DATA --out "$RUN"/honey_item3    # add --quick for a short check
python code/check_shuffle_acq.py $DATA
python code/item3_extra_tables.py $DATA "$RUN"/honey_item3

# 4. Final test on acquisition 6 (opened once), sizes, benchmark
python code/run_item4.py         --data $DATA --item3 "$RUN"/honey_item3 --out "$RUN"/honey_item4

# 5. Paper tables and figures (from saved results only; no dataset or torch needed)
python code/make_paper_figures_tables.py --results "$RUN" --out "$RUN"/paper_figures
```

Optional: `python code/pilot_m1.py --data $DATA --out "$RUN"/honey_pilot --m0_curves "$RUN"/results_m0/curves_m0.csv` (seed-0 pilot). `profile_m0.py` and `fig_m0_arch.py` take no arguments and write to the current folder.

Notes:
- For a quick check, run individual scripts with `--quick` where supported; quick outputs are not substitutes for the final experiments.
- Default output folders inside `run_item3.py`, `run_item4.py` and `pilot_m1.py` point to Google Drive (`/content/drive/MyDrive/...`), where we ran them. Always pass `--out` (and `--item3`) as above.
- `run_item4.py` writes `protocol_frozen.json` before evaluating acquisition 6. If this file already exists in the output folder, the script checks that every model file has the same hash and stops otherwise. To rerun from scratch, use a new `--out` folder. If `logits_test_and_dev.npz` exists, the script reuses the saved logits for later analyses.
- Training is seeded (seeds 0, 1, 2 set initial weights and batch order). `run_item3.py` and `run_item4.py` check that the rebuilt models reproduce the saved development results (105 checks passed in our run).

## 6. Reproduce each table and figure in the paper

| Paper item | How to reproduce | File |
|---|---|---|
| Table 1 (dataset) | `dataset_analysis.py` | `results/milestone1/dataset_report.txt`, `counts_product_x_level.csv` |
| Table 2 (main results, test) | `make_paper_figures_tables.py` | `results/paper_figures/table2_main.csv` |
| Table 3 (ablation, E4) | `make_paper_figures_tables.py` | `results/paper_figures/table3_ablation.csv` |
| Table 4 (paired differences) | `make_paper_figures_tables.py` | `results/paper_figures/table4_paired_differences.csv` |
| Table 5 (E1 per product and seed) | `make_paper_figures_tables.py` | `results/paper_figures/table5_e1_per_product.csv` |
| Table 6 (development vs. test) | `make_paper_figures_tables.py` | `results/paper_figures/table6_dev_vs_test.csv` |
| Figure 1 (M2 architecture) | Schematic based on `code/src/model_m0.py`, `code/train_m1.py` and the INT8 export in `code/run_item3.py` | Included in the submitted report; no standalone figure-generation script is provided |
| Figure 2 (test results) | `make_paper_figures_tables.py` | `results/paper_figures/fig2_test.png` |
| Figure 3 (latency) | `make_paper_figures_tables.py` | `results/paper_figures/fig3_latency.png` |
| Figure 4 (error analysis) | `make_paper_figures_tables.py` | `results/paper_figures/fig4_error.png` |
| Figure 5 (M0 loss curves) | `train_m0.py` | `results/results_m0/fig_m0_loss_curves.png` |
| Operator profile, calibration-range check, file sizes | `run_item4.py` | `results/honey_item4/operator_profile.csv`, `calibration_range_check.csv`, `onnx_sizes_21_folds.csv` |

To reproduce **Tables 2–6 and Figures 2–5** directly from the committed result files, without retraining or downloading the dataset:

```bash
python code/make_paper_figures_tables.py --results results --out reproduced_figures
```

Table 1 is available from `results/milestone1/counts_product_x_level.csv` and can be regenerated with the data-preparation command above.

## 7. Hardware and compute

- Training: Google Colab CPU runtime (no GPU). Recorded run times: `train_m0.py` 33.3 min, `run_item3.py` 27.5 min, `run_item4.py` 6.0 min. The `train_m1.py` run time was not recorded.
- Evaluation and benchmark: AMD EPYC 7B12 CPU (AVX2; no AVX-512 or VNNI), ONNX Runtime with one thread, batch sizes 1, 64 and 1024, 3 separate processes × 3 interleaved rounds (`results/honey_item4/environment.json`).
- Peak process memory during M0 training: 580 MB. No GPU is needed.

## 8. Final results

Test set (acquisition 6, 950 spectra from 38 images; mean ± std over 3 seeds; argmax threshold; pooled):

| Model | Acc. (%) | Bal. acc. (%) | F1 (%) | Low-level det. (%) | False alarm (%) | Size (MB) | Latency (ms, batch 1) |
|---|---|---|---|---|---|---|---|
| M0 | 79.3 ± 3.9 | 62.4 ± 3.0 | 87.5 ± 2.6 | 81.6 ± 5.9 | 64.2 ± 3.1 | 0.198 | 0.0208 |
| M1 | 79.6 ± 3.8 | 61.2 ± 3.5 | 87.8 ± 2.7 | 83.6 ± 9.2 | 68.0 ± 10.5 | 0.198 | 0.0209 |
| M2 | 79.2 ± 2.6 | 59.6 ± 4.0 | 87.6 ± 2.1 | 83.8 ± 9.0 | 71.2 ± 13.6 | 0.055–0.056 | 0.0253 |

Each exported detection model has 49,154 parameters. M1 has 65 additional parameters during training only.

All result files are in `results/`. The main ones are `results/honey_item4/test_summary.csv` (test), `results/honey_item4/test_paired_differences.csv` (E1–E4) and `results/honey_item3/table_heldout.csv` (development).

## 9. Research portfolio and demo

- [Public GitHub repository / research portfolio](https://github.com/jumanah95/honey-adulteration)
- [Recorded video demo](https://drive.google.com/file/d/1R_LplSJ1JzS1uR6jivz944TnALefknKm/view?usp=sharing)
- [Interactive HoneySense HTML demo](HoneySense_Demo.html): download the file and open it in a web browser.

## 10. Citation and license

Dataset: Phillips et al. (2021), CC BY 4.0. Code: written for CS4085 coursework.
