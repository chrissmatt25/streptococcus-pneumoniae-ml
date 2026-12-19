# Pneumococcal community-acquired pneumonia prediction

Research code for source-model development in NACREG and cross-cohort predictor alignment. This is a reproducibility review, not clinical software. The 36-input analysis below has no external performance estimate.

## Reproduce the source audit

Use Python 3.12 in an isolated environment. Download the original **Database NACREG 1 v21feb2018.xls** from [Dryad](https://doi.org/10.5061/dryad.r282vk6). Keep it outside the repository. Do not re-save or reorder it. From the repository root:

```sh
python -m pip install -r requirements-source.txt
python scripts/reproduce_source.py /path/to/nacreg.xls
python scripts/check_source.py
```

The script verifies the workbook digest and archived split membership. It uses only the public source workbook and the feature names in config/canonical_shared_feature_schema.csv. Local conversion notes in that older file are NOT approved rules for scoring another cohort. No hospital data or credentials are needed. Aggregate outputs go to outputs/source_review/. No fitted models or patient-level outputs are exported.

## Review protocol

- 2302 episodes. The label indicates pneumococcus in either organism field; absence of evidence is not a confirmed negative. Preserve the original stratified partitions (1610/346/346). Earlier model-family selection used test results, so this is not a pristine external test.
- Exclude albumin, pH, urea and alcohol history for the revised analysis. The pH transformation is relevant only to the 39-input comparator. Median imputation, scaling and forest fitting occur within each of five grouped training folds. Repeated home-place and case keys are grouped, not assumed to establish person identity.
- Select depth and leaf size by mean average precision. Fit sigmoid calibration and select the F2 threshold on validation only. Refit variants with the revised forest settings and their own validation threshold, except for the documented-testing subset (no refit) and earlier benchmark (leaf 16). Record exact settings and thresholds in settings.json. All seeds 42.
- The revised analysis reproduces a questionable temperature rule. There are 98 temperatures of 99 and 73 simultaneous 99 patterns across five vitals. Do not treat the rule as validated. Compare no_temperature, pattern_mask and no_five_vitals. The mask is exploratory; isolated 99s in other fields are not automatically missing. Other measurement scales also require verification.
- Training-only coverage excludes sodium (804/1610); full-cohort coverage includes it (1160/2302). The latter is descriptive, not training-only selection. The flag model adds indicators for ≥20% missing in training.
- metrics.csv: nine original evaluations plus three vital-sign stress tests, each with seven metrics, counts and conditional percentile intervals from 2000 unstratified episode resamples. calibration.csv: offset intercept and free-intercept slope. bins.csv, distribution.csv, source.pdf and source.png: source calibration and score distribution. dependence.csv: 50 permutations per input; not causal. coverage.csv counts recorded values, not confirmed valid measurements.
- Verify counts independently and compare with results/source_review_expected.csv. The checker is a regression test, not independent clinical or statistical sign-off. Do not choose a cleaning rule by test performance.

## Earlier analyses

Archived notebooks, earlier results, separate environment files, the November audit and older threshold settings document previous model versions. They are not the run path above. Do not attribute any earlier hospital result to the revised model. No clinical threshold, local calibration, population prevalence or deployment readiness is established. Do not upload patient records, restricted documents or identifiers.
