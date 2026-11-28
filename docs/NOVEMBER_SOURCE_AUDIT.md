# November NACREG source audit (draft)

This additive review workflow does not replace the September benchmark, change the published model configuration, or report new hospital performance.

- Reconstructs the 40 source candidates from the public NACREG workbook and checks the original partition membership using SHA-256 digests of sorted zero-based row indices.
- Checks repeated research keys without printing keys, and evaluates the frozen model in source test episodes with documented microbiological testing.
- Reproduces the 39-predictor September source benchmark and fits a provisional 36-predictor source model excluding albumin, pH, urea/BUN and alcohol history. The new search refits preprocessing inside each grouped training fold. The earlier benchmark used the source test set for model-family comparison; this audit does not treat it as untouched.
- Reports aggregate source performance and conditional bootstrap calibration intervals, not clinical readiness or final manuscript results.

Run from the repository root with the public [NACREG workbook](https://doi.org/10.5061/dryad.r282vk6):

```sh
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0 xlrd==2.0.1
python scripts/november_source_audit.py /path/to/nacreg.xls
```

Verified with Python 3.12. The script writes aggregate JSON to standard output; no local hospital input, case-level predictions, workbook, or fitted models are required in the repository.
