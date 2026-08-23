# Validation workflow

This note summarises the analysis used for the manuscript.

## 1. Source model

The harmonised NACREG dataset is split using a stratified 70/15/15 design:

- 70% training
- 15% validation
- 15% held-out test

The cost-sensitive Random Forest is fitted on training only. The validation split is then used for sigmoid calibration and source-threshold selection. The test set is used after these decisions are fixed.

## 2. Why the model is not retrained on KWH

The KWH pilot contains only 25 cases. Training another 40-feature Random Forest on such a small target sample would be unstable and would no longer represent a clean external evaluation.

The main manuscript analysis therefore keeps the source pipeline frozen and applies it to all 25 KWH cases.

## 3. Primary result

NACREG held-out test:

- ROC-AUC: 0.674
- PR-AUC: 0.142
- Brier score: 0.055

KWH all-case frozen-source evaluation:

- ROC-AUC: 0.860
- sensitivity: 0.600
- specificity: 0.800
- balanced accuracy: 0.700
- TP / FP / FN / TN: 9 / 2 / 6 / 8

The source threshold used for the KWH classification was 0.04834.

## 4. Interpretation

The KWH sample was deliberately enriched with pneumococcal-positive cases. Therefore, prevalence-dependent quantities such as PR-AUC, precision, Brier score, and the absolute probability scale are not estimates of routine hospital performance.

The result is best interpreted as a pilot test of whether discrimination is retained after cross-cohort variable alignment.

## 5. Supplementary local-threshold checks

Two local-threshold sensitivity analyses were also run:

- 70% KWH threshold selection / 30% evaluation
- 30% KWH threshold selection / 70% evaluation

The Random Forest itself stays frozen in both analyses. Repeated stratified splitting is included to show the instability caused by the small local sample.
