# Data files

Patient-level data are not stored in this repository.

To run the notebooks, place the required files in this folder if you have authorised access.

## Manuscript validation notebook

`02_kwh_external_validation.ipynb` expects:

```text
nacreg_canonical_shared_features.csv
kwh_canonical_shared_features_clean_units.csv
```

Both files should contain the harmonised 40-feature representation and the binary outcome column:

```text
SPn_positive
```

The source NACREG file contains the harmonised source cohort. The KWH file contains the local pilot cohort after the variable-mapping and unit-harmonisation steps described in the manuscript.

## Original FYP notebook

`01_fyp_source_model.ipynb` expects the original NACREG workbook:

```text
Database+NACREG+1+v21feb2018.xls
```

The NACREG source dataset is available through Dryad:

https://doi.org/10.5061/dryad.r282vk6

## KWH data

The KWH patient-level data are not publicly released. Access is subject to the relevant institutional governance and data-use requirements.
