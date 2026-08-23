# Generated outputs

This folder is used for aggregate outputs generated when the notebooks are run locally.

The main validation notebook writes files such as:

```text
source_test_summary.csv
kwh_primary_external_validation.csv
kwh_threshold_sensitivity.csv
kwh_repeated_split_summary.csv
permutation_importance_nacreg_test.csv
```

These files are generated locally and are ignored by Git by default. Patient-level predictions should not be committed to the public repository.
