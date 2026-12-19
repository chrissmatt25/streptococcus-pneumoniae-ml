"""Compare a clean run with aggregate test evidence and recompute count metrics."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
actual = pd.read_csv(root / "outputs/source_review/metrics.csv")
expected = pd.read_csv(root / "results/source_review_expected.csv")
keys = ["model", "metric"]
def ordered(frame):
    return frame.set_index(keys, verify_integrity=True).sort_index()

pd.testing.assert_frame_equal(ordered(actual), ordered(expected), atol=1e-8, rtol=1e-7)
if len(actual) != 84 or actual.model.nunique() != 12:
    raise ValueError("Incomplete evaluation matrix")
for name, group in actual.groupby("model"):
    r = group.iloc[0]
    n = 311 if name == "tested" else 346
    if r.TP+r.FN != 21 or r.TN+r.FP != n-21 or len(group) != 7:
        raise ValueError(name)
    recall = r.TP / 21
    specificity = r.TN / (n-21)
    obs = group.set_index("metric").point
    np.testing.assert_allclose(
        obs[["Sensitivity","Specificity","Balanced accuracy","Precision"]],
        [recall, specificity, (recall+specificity)/2, r.TP/(r.TP+r.FP)])
print("PASS: 84 metric rows, 12 evaluations; source only")
