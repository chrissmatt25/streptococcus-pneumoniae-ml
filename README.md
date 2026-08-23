# Streptococcus pneumoniae CAP prediction and KWH validation

This repository contains the code used for my final-year project (FYP) source model and the later local validation work prepared for the manuscript.

The prediction target is **pneumococcal-positive community-acquired pneumonia (CAP)**. The original source model was developed using the NACREG adult CAP dataset. For the manuscript, I rebuilt the model using the 40 predictors that could be aligned between NACREG and Kwong Wah Hospital (KWH), calibrated the source model using NACREG validation data, and then applied the frozen pipeline to the KWH pilot cohort.

**Public repository:** https://github.com/chrissmatt25/streptococcus-pneumoniae-ml

## Repository structure

```text
.
├── notebooks/
│   ├── 01_fyp_source_model.ipynb
│   ├── 02_kwh_external_validation.ipynb
│   └── 03_ablation_study.ipynb
├── config/
│   ├── canonical_shared_feature_schema.csv
│   ├── final_model_settings_and_thresholds.json
│   └── shared_feature_list.csv
├── data/
│   └── README.md
├── outputs/
│   └── README.md
├── results/
│   ├── strategy_comparison_summary.csv
│   ├── permutation_importance_nacreg_test.csv
│   ├── ablation_compact_summary.csv
│   └── README.md
├── manuscript/
│   └── data_availability_statement.tex
├── docs/
│   └── VALIDATION_WORKFLOW.md
├── .gitignore
├── requirements.txt
└── README.md
```

## What each notebook does

### `01_fyp_source_model.ipynb`

This is a cleaned version of the original FYP workflow. It keeps the original logic for:

- construction of the pneumococcal-positive outcome;
- removal of outcome leakage variables;
- early predictor selection;
- preprocessing;
- stratified 70/15/15 splitting; and
- source-model training and evaluation.

The original FYP used a larger predictor set. The manuscript model is rebuilt separately using the 40 predictors shared between NACREG and KWH.

### `02_kwh_external_validation.ipynb`

This is the main notebook for the manuscript validation. It includes:

- the same stratified NACREG 70/15/15 split;
- a regularised cost-sensitive Random Forest fitted on NACREG training only;
- sigmoid calibration using NACREG validation only;
- source threshold selection before KWH evaluation;
- the primary frozen-source evaluation on all 25 KWH cases;
- two supplementary local-threshold sensitivity analyses;
- permutation importance on the held-out NACREG test set using `sklearn.inspection.permutation_importance`; and
- repeated KWH split checks to show why very small local subsets are unstable.

### `03_ablation_study.ipynb`

This contains the component-removal analyses used during manuscript preparation. It compares the full harmonised pipeline with simpler alternatives, including direct mappings only and removal of source calibration or Random Forest regularisation.

## Data

**No patient-level data are included in this repository.**

The NACREG source dataset is available from Dryad:

- DOI: https://doi.org/10.5061/dryad.r282vk6

The KWH patient-level dataset is not public because it is subject to institutional governance and data-use restrictions.

If you have authorised access to the required files, place them in the `data/` directory. See [`data/README.md`](data/README.md) for the expected filenames.

## Environment

I used Python and scikit-learn. A simple environment can be set up with:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Then install the packages:

```bash
pip install -r requirements.txt
```

Start Jupyter:

```bash
jupyter lab
```

## Recommended run order

For the manuscript validation:

1. Put the authorised harmonised NACREG and KWH CSV files in `data/`.
2. Run `notebooks/02_kwh_external_validation.ipynb` from top to bottom.
3. Check the aggregate files written to `outputs/`.
4. Run `notebooks/03_ablation_study.ipynb` only if the component-removal analysis is required.

The original FYP notebook can be run independently if the original NACREG `.xls` file is available.

## Main validation result

The primary KWH analysis does **not** retrain the Random Forest, recalibrate on KWH, or select a new KWH threshold. The source pipeline is fixed first using NACREG and then applied to all 25 KWH cases.

### NACREG held-out test

| n | Positive | ROC-AUC | PR-AUC | Brier score |
|---:|---:|---:|---:|---:|
| 346 | 21 | 0.674 | 0.142 | 0.055 |

### KWH primary external evaluation

| n | Positive | ROC-AUC | PR-AUC* | Sensitivity | Specificity | Balanced accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 15 | 0.860 | 0.878 | 0.600 | 0.800 | 0.700 |

The locked NACREG source threshold was **0.04834**. At this threshold, the KWH confusion matrix was:

- true positives: 9
- false positives: 2
- false negatives: 6
- true negatives: 8

\*The KWH pilot cohort was outcome-enriched. PR-AUC, precision, Brier score, and absolute predicted probabilities should therefore not be interpreted as population-level estimates for routine KWH CAP admissions.

## Final manuscript model settings

The harmonised source model used:

- 40 shared predictors;
- 300 Random Forest trees;
- maximum depth 4;
- minimum samples per split 30;
- minimum samples per leaf 16;
- maximum feature fraction 0.75;
- bootstrap sample fraction 0.70;
- `balanced_subsample` class weighting; and
- random seed 42.

Permutation importance was calculated on the held-out NACREG test set using average precision and 50 repeats.

## Component-removal check

The manuscript ablation notebook also reproduces the main component-removal comparison. The full harmonised pipeline used 40 shared predictors. A direct one-to-one mapping subset used 21 predictors. Removing sigmoid calibration did not change discrimination but increased the NACREG test Brier score from 0.055 to 0.143. The unregularised Random Forest had a lower NACREG PR-AUC (0.118) and lower KWH ROC-AUC (0.750) than the final regularised model.

## Reproducibility notes

The main rules I followed are:

1. preprocessing is fitted using NACREG source data, not KWH;
2. the Random Forest is trained on NACREG training only;
3. sigmoid calibration is fitted on NACREG validation only;
4. the source threshold is selected on NACREG validation only;
5. the NACREG test set is kept held out until the source pipeline is fixed; and
6. the main KWH result evaluates the frozen source pipeline on all 25 local cases.

The KWH cohort is small and outcome-enriched, so the local results should be treated as a **pilot external evaluation**, not as evidence that the model is ready for clinical deployment.

## Privacy

Raw clinical data, harmonised patient-level data, fitted models, and case-level predictions are intentionally excluded from this repository. The `.gitignore` also blocks common clinical-data and model-output file types from accidental commits.
