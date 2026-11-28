"""Aggregate-only source audit; no new split and no local records."""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workbook", type=Path, help="Path to the public NACREG XLS workbook")
root = Path(__file__).resolve().parent.parent
raw = pd.read_excel(parser.parse_args().workbook)
schema = pd.read_csv(root / "config/canonical_shared_feature_schema.csv")

def locate(name):
    matches = [c for c in raw.columns if c.strip() == name.strip()]
    if len(matches) != 1:
        raise KeyError(f"Expected one NACREG field matching {name!r}; found {len(matches)}")
    return matches[0]


def binary(series):
    return series.astype(str).str.strip().str.lower().map(
        {"yes": 1.0, "no": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}
    )


X = pd.DataFrame(index=raw.index)
for _, row in schema.iterrows():
    columns = [locate(name) for name in row.nacreg_source_columns.split(" | ")]
    if row.feature_type == "binary":
        X[row.canonical_feature] = pd.concat([binary(raw[c]) for c in columns], axis=1).max(axis=1)
    else:
        X[row.canonical_feature] = pd.to_numeric(raw[columns[0]], errors="coerce")

# Historical source rules are retained only for exact auditability. The pH rule
# is flagged in the manuscript and a no-pH sensitivity model is required.
X.loc[X.temperature_c > 60, "temperature_c"] /= 10
X.loc[X.ph > 14, "ph"] /= 100

organism_1 = raw["Organism 1"].astype(str).str.contains(
    r"streptococcus\s*pneumoniae", case=False, regex=True, na=False
)
organism_2 = raw["Organism 2"].astype(str).str.contains(
    r"streptococcus\s*pneumoniae", case=False, regex=True, na=False
)
y = (organism_1 | organism_2).astype(int).to_numpy()

development, te = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=42)
tr, va = train_test_split(development, test_size=0.15 / 0.85, stratify=y[development], random_state=42)
split = {"train": tr, "validation": va, "test": te}
archived = {
    "train": "c5eaf6fb71ab25bdb1d4f88afe10fe72c46bc0dae00d3797b92a15de6f7cba70",
    "validation": "f4e50efa91503bc1b2f0abca1b28b73be98205e9fa961572fcae8130217ebc8c",
    "test": "563926309a662c77b04ce0d623edabdb3fe517d8d8fa761b20fd56bc670e4024",
}
for partition, indices in split.items():
    digest = hashlib.sha256(",".join(map(str, sorted(indices))).encode()).hexdigest()
    if digest != archived[partition]:
        raise ValueError(f"Workbook does not reproduce archived {partition} membership")
warnings.filterwarnings("ignore", message="Setting penalty=None will ignore the C and l1_ratio parameters")
keys = ["Subject's Home Place", "Case #"]
split_by_row = pd.Series({int(i): k for k in ("train", "validation", "test") for i in split[k]})
duplicates = [
    {"rows": len(g), "partitions": sorted(split_by_row.loc[g.index].unique().tolist()),
     "fields_differing": int((g.nunique(dropna=False) > 1).sum())}
    for _, g in raw[raw.duplicated(keys, keep=False)].groupby(keys, dropna=False)
]
test_cols = [c for c in raw if "Any of the following type" in c
             and c.strip().startswith(("[Respiratory cultures]", "[Blood cultures]", "[Pneumococcal Urinary Antigen]"))]
assert len(test_cols) == 3
documented = raw[test_cols].apply(lambda col: col.astype(str).str.strip().str.lower().eq("yes")).any(axis=1).to_numpy()

def assess(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    return {"n": len(y), "events": int(y.sum()), "roc_auc": roc_auc_score(y, p),
            "average_precision": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "sensitivity": float(tp/(tp+fn)), "specificity": float(tn/(tn+fp)),
            "precision": float(tp/(tp+fp)) if tp+fp else None,
            "counts_TN_FP_FN_TP": [int(v) for v in (tn, fp, fn, tp)]}

def calibration(y, z):
    a = brentq(lambda b: np.sum(expit(z+b)-y), -100, 100)
    f = LogisticRegression(C=np.inf, max_iter=300, tol=1e-9).fit(z[:, None], y)
    return np.array([a, f.coef_[0,0]])

def run(excluded, tune=False):
    features = [c for c in X if c not in excluded]
    forest = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_split=30,
        min_samples_leaf=16, max_features=.75, max_samples=.70,
        class_weight="balanced_subsample", random_state=42, n_jobs=1)
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), forest)
    training = X.iloc[tr][features]
    if tune:
        # Known repeated research keys stay within one fold; they do not
        # establish patient identity. Preserve the outer split unchanged.
        groups = raw.groupby(keys, dropna=False).ngroup().to_numpy()[tr]
        assert not pd.isna(groups).any()
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        search = GridSearchCV(pipe, {
            "randomforestclassifier__max_depth": [3, 4, 6],
            "randomforestclassifier__min_samples_leaf": [10, 16, 24],
        }, cv=cv, scoring="average_precision", n_jobs=3, error_score="raise")
        search.fit(training, y[tr], groups=groups)
        pipe = search.best_estimator_
        tuning = {"best_params": search.best_params_, "mean_cv_average_precision": search.best_score_}
    else:
        pipe.fit(training, y[tr])
        tuning = None
    model = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
    model.fit(X.iloc[va][features], y[va])
    pv = model.predict_proba(X.iloc[va][features])[:,1]
    pr, re, t = precision_recall_curve(y[va], pv)
    f2 = 5*pr[:-1]*re[:-1]/np.maximum(4*pr[:-1]+re[:-1], 1e-15)
    idx = np.lexsort((-pr[:-1], -re[:-1], -f2))[0]
    threshold = t[idx]
    p = model.predict_proba(X.iloc[te][features])[:,1]
    yt = y[te]
    eligible = documented[te]
    z = logit(np.clip(p, 1e-12, 1-1e-12))
    rng = np.random.default_rng(42)
    values = []
    # Unstratified episode resampling preserves event-rate uncertainty.
    for _ in range(2000):
        i = rng.integers(0, len(te), len(te))
        if len(np.unique(yt[i])) == 2:
            values.append(calibration(yt[i], z[i]))
    return {"excluded": excluded, "n_features": len(features), "threshold": threshold, "tuning": tuning,
            "all_test": assess(yt,p,threshold),
            "documented_testing_test": assess(yt[eligible],p[eligible],threshold),
            "calibration_intercept_slope": calibration(yt,z).tolist(),
            "calibration_ci95_intercept_slope": np.quantile(values,[.025,.975],axis=0).T.tolist(),
            "calibration_bootstrap_valid": len(values)}

ph = pd.to_numeric(raw["pH"], errors="coerce")
print(json.dumps({
    "repeat_key_groups": duplicates,
    "ph_n_above_14": int(ph.gt(14).sum()),
    "ph_n_below_6_after_prior_rule": int(ph.mask(ph.gt(14), ph/100).lt(6).sum()),
    "documented_test_counts": {"all": int(documented.sum()), "positive": int(y[documented].sum())},
    "baseline_reproduction": run(["albumin_g_dl"]),
    "provisional_fold_tuned_model": run(["albumin_g_dl", "ph", "urea_mg_dl", "alcohol_history"], tune=True),
}, indent=2))
