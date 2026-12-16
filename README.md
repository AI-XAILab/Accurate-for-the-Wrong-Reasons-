# Shortcut-Aware, Explanation-Quality-Aware Model Selection for 5G/B5G Intrusion Detection

[![tests](https://github.com/AI-XAILab/QXAIF/actions/workflows/tests.yml/badge.svg)](https://github.com/AI-XAILab/Accurate-for-the-Wrong-Reasons-/actions/workflows/tests.yml)

QXAIF selects among candidate intrusion detectors by **explanation quality within an
explicit detection-performance tolerance**. It

1. **audits the data** for identifier, ordering and host-fingerprint columns
   (record index, file offset, TTL, source port …), duplicates across partitions and
   label ambiguity;
2. explains **every candidate with the same model-agnostic Shapley estimator** in one
   standardised feature space;
3. scores **faithfulness** against random feature orderings, **robustness** against
   the estimator's own repeatability, and **simplicity** without tuned thresholds;
4. selects the model with the best explanations among those within a stated F1
   tolerance δ (optionally a minimum per-class recall), and reports the **uncertainty
   and weight sensitivity** of every selection (multi-seed frequencies, δ sweep,
   Pareto set, Dirichlet weight sampling).

Every table and figure of the paper is generated from raw per-sample outputs by the
scripts in this repository.

## Headline results

Five detectors (DT, RF, GBDT, MLP, DNN), three datasets, five independent splits.
F1 in % on the test partition (malicious class for binary, macro over attack types
for multiclass); "full" = conventional feature set that removes only IP addresses and
the row index, "clean" = shortcut columns also removed.

| Dataset | Task | Best F1, full | Best F1, clean | Best explanation quality (QXAI) | Constrained choice, δ = 0.5 |
|---|---|---|---|---|---|
| 5G-NIDD | binary | 99.97 | 72.73 (DT) | MLP (0.747) | MLP (5/5 splits) |
| 5G-NIDD | multiclass | 99.89 | 90.82 (GBDT) | DT (0.808) | DT (4/5) |
| 5GC-PFCP | binary | 98.79 | 98.05 (RF) | MLP (0.791) | **GBDT (5/5)** |
| 5GC-PFCP | multiclass | 88.64 | 86.39 (GBDT) | MLP (0.753) | GBDT (5/5) |
| 5GAD | binary | 99.92 | 99.86 (GBDT) | DT (0.780) | DT (4/5) |
| 5GAD | multiclass | 99.96 | 96.40 (RF) | DT (0.865) | DT (4/5) |

* Without `Seq`, `Offset` and the TTL/hop columns, **49 % of 5G-NIDD flows share
  their exact feature vector with a flow of the opposite class**; no classifier can
  exceed 81.9 % accuracy on these features.
* With one common explainer, MLPs or single decision trees have the best explanation
  quality in every setting, random forests in none (tree ensembles have much less
  stable attributions under small perturbations).
* The explanation-quality winner is stable across splits but clearly separated from
  the runner-up in only one of six settings; the selected model depends on δ in every
  setting.

![Accurate for the wrong reasons: standard practice vs. QXAIF](results/figures/fig_framework.png)

*Left: a 5G-NIDD detector trained on all columns reaches 99.97 % F1, and its Shapley explanation, which scores as faithful and concise, rests on the row index of the log and the TTL of the attack host. Right: after the audit removes such capture artefacts, the explanation rests on traffic behaviour and the score is honest (72.7 %; 49 % of the flows are inseparable). QXAIF then explains every candidate with one estimator, scores the explanations against reference levels and selects the best-explained detector within δ points of the best F1.*

![Robustness of attributions](results/figures/fig_robustness.png)

## IFIP SEC 2027 version (LNCS, 14 pages)

The conference paper adds three checks to the main study. All are scripted and
their outputs are in this repository.

| Check | Command | Output |
|---|---|---|
| Is tree-attribution instability an estimator artefact? (8 vs. 64 permutations, 8 vs. 32 background rows, exact interventional TreeSHAP) | `python experiments/estimator_check.py --seeds 0 1` (needs `shap`) | `results/estimator_check.csv` |
| Do the selections survive removing repeated (features, label) rows *before* splitting? | `python run_all.py --config configs/dedup.json` | `results_dedup/` |
| Do they survive a robust noise scale (IQR/1.349 instead of the SD)? | `python run_all.py --config configs/robust_iqr.json` | `results_robust_iqr/` |
| ... and keeping rows whose prediction flips under noise? | computed from the saved attributions by `make_tables_lncs.py` | `results/flips_kept.csv` |

Figures and tables of the LNCS version (Fig. 1 is drawn in TikZ, `results/figures_lncs/fig_overview.tex`, and compiled with the paper so that its fonts match):

```bash
python make_figures_lncs.py --results results --out results/figures_lncs
python make_tables_lncs.py  --results results --dedup results_dedup --iqr results_robust_iqr --out results/tables_lncs
```

Key outcomes: exact TreeSHAP gives the same top-5 overlap under 1 % noise as the study
estimator (trees 0.65–0.79 vs. neural networks 0.96–0.97), so tree-ensemble instability
is a property of the models; de-duplication removes 46–56 % of the 5G-NIDD rows and
changes the constrained choice on 5G-NIDD attack type and on 5GAD, while 5GC-PFCP (no
duplicates) is unaffected by every variation.

## Installation

```bash
git clone https://github.com/AI-XAILab/QXAIF.git
cd QXAIF
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python ≥ 3.10. The core pipeline needs only NumPy (≥ 2.0), pandas, SciPy,
scikit-learn and matplotlib. Optional extras (`pip install -r requirements-optional.txt`):
`xgboost` (extra candidate), `shap` (TreeSHAP agreement check), `lightgbm`
(LightGBM screening).

## Quick start (no data needed)

```bash
python tests/test_core.py                  # unit tests: Shapley estimator and metrics
python make_synthetic.py                   # synthetic flows with planted shortcuts
python run_all.py --config configs/synthetic.json   # ~3 min end-to-end smoke test
```

## Reproducing the paper

1. Place the three datasets in `data/` (see [data/README.md](data/README.md)):
   `data/5G-NIDD.csv`, `data/5GC_PFCP.csv`, `data/5GAD.csv`.
2. Run the study (resumable; about 90 minutes on two CPU cores):
   ```bash
   python run_all.py --config configs/paper.json
   ```
3. Regenerate the LaTeX tables and figures:
   ```bash
   ./build_paper.sh results path/to/paper     # writes path/to/paper/{tables,figures}
   ```

Runs are deterministic given the seeds: a complete re-run reproduces
`results/summary.csv` to within 2·10⁻⁵ (floating-point noise).

## Outputs

| Path | Content |
|---|---|
| `results/summary.csv` | one row per dataset × task × feature regime × screening × seed × model: validation and test metrics, all quality components, bootstrap CI of QXAI |
| `results/leak_test.csv` | single-column audit (depth-4 tree on one source column) |
| `results/e2e.csv` | two-stage IDS (detector → attack-type classifier) |
| `results/tables/*.tex`, `results/figures/*` | every table and figure of the paper (`tab_main`, `tab_selection_main`, `tab_data` and `fig_*` are used in the main text) |
| `results/weight_shares.csv` | numeric output of the weight-sensitivity analysis |
| `results/config_used.json` | exact configuration of the reported run |
| `results/run_meta.jsonl` | per-run metadata: split sizes, class counts, duplicates, label ambiguity, dropped columns |
| `results/raw/<run>/` | per-sample outputs and attributions, needed only for the attribution figures (not tracked in git; download `results_raw.zip` from the [Releases](https://github.com/AI-XAILab/QXAIF/releases) page and unzip in the repository root) |

## Repository layout

```
qxaif/
  data.py        loading, splitting (random / group / time), leakage-safe preprocessing,
                 duplicate and label-ambiguity statistics
  screening.py   feature screening: none | mutual information | LightGBM + TreeSHAP
  models.py      candidate detectors and their hyper-parameters (single source of truth)
  explain.py     permutation-Shapley estimator (antithetic permutations, fixed background)
  metrics.py     faithfulness, robustness, simplicity, AHP weights
  evaluate.py    one run -> raw per-sample outputs + summary rows
  selection.py   selection policies, delta sweep, Pareto set, weight sensitivity, stability
  audit.py       single-column shortcut audit, two-stage end-to-end evaluation
  report.py      LaTeX tables
run_all.py       orchestrates the study (resumable)
make_figures.py  publication figures (validated colour-blind-safe palette, PDF + PNG)
inspect_columns.py  lists columns of a CSV and flags likely shortcut columns
make_synthetic.py   synthetic data for smoke tests
configs/         paper.json (reported study), synthetic.json (smoke test)
tests/           unit tests
```

## Method in brief

| Component | Definition |
|---|---|
| Attribution | interventional Shapley values of the predicted-class probability, 8 antithetic permutations, 8 training background rows; identical for all models |
| Faithfulness S_f | deletion and insertion areas vs. 5 random orderings, normalised at dataset level (0.5 = random); Spearman agreement with single-feature ablation |
| Robustness S_r | top-5 Jaccard and normalised L1 distance under per-feature Gaussian noise σ ∈ {0.01, 0.05, 0.1}; common random numbers; prediction flips excluded; zero-noise repeatability reported |
| Simplicity S_c | share of features needed for 80 % of attribution mass, Gini coefficient |
| QXAI | 0.558·S_f + 0.320·S_r + 0.122·S_c (AHP, CR = 1.6 %) |
| Selection | argmax QXAI over models with validation F1 ≥ best − δ (and optional min. per-class recall) |

Selection uses the validation partition only; the test partition is used only to
report performance.

## Adding a dataset

1. `python inspect_columns.py data/my.csv --label "<attack column>"` to list columns
   and flag identifier / ordering / fingerprint candidates.
2. Add an entry to `configs/paper.json` (label columns, benign values, `drop_columns`,
   `shortcut_columns`, optional `alt_split` with a `time_column` or `group_column`).
3. Run `python run_all.py --config configs/paper.json --datasets <name>`.

## Notes

* GBDT is scikit-learn's `HistGradientBoostingClassifier`. To add XGBoost as a sixth
  candidate, install `xgboost` and add `"XGB"` to `MODEL_NAMES` in `qxaif/models.py`.
* MLP and DNN are scikit-learn multilayer perceptrons (ReLU, Adam, L2, early stopping
  with patience 20).
* 5G-NIDD is used as a class-stratified subsample of 200,000 flows (`max_rows`).

## Citation

If you use this code, please cite the accompanying paper (see [CITATION.cff](CITATION.cff)).

## License

MIT — see [LICENSE](LICENSE). The datasets are subject to the licences of their
respective authors.
