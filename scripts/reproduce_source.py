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
root = Path(__file__).resolve().parent
book = parser.parse_args().workbook
if hashlib.sha256(book.read_bytes()).hexdigest() != "5ba60417452ad49ee3cdf156f3e35c5602d8165b9b2bd401281d42d1b005cb27":
    raise ValueError("Expected original NACREG v21feb2018 XLS. Do not re-sort or resave.")
raw = pd.read_excel(book)
schema = pd.read_csv(root.parent / "config/canonical_shared_feature_schema.csv")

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
vitals = ["heart_rate", "respiratory_rate", "systolic_bp", "diastolic_bp", "temperature_c"]
all_99 = X[vitals].eq(99).all(axis=1)
above_60 = X.temperature_c.gt(60)
print("Five 99s / temperature 99 / temperature >60:", int(all_99.sum()),
      int(X.temperature_c.eq(99).sum()), int(above_60.sum()))
X.loc[above_60, "temperature_c"] /= 10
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

def run(excluded, tune=False, indicators=False, leaf=10, calibrated=True, audit_mask=False):
    features = [c for c in X if c not in excluded]
    forest = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_split=30,
        min_samples_leaf=leaf, max_features=.75, max_samples=.70,
        class_weight="balanced_subsample", random_state=42, n_jobs=1)
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), forest)
    training = X.iloc[tr][features]
    Z = X[features].copy()
    if audit_mask:
        # Stress test only: not a claim about the codebook. Preserve other 99s.
        Z.loc[all_99, vitals] = np.nan
        Z.loc[above_60, "temperature_c"] = np.nan
    if indicators:
        for c in features:
            if training[c].isna().mean() >= .20:
                Z[c+"_missing"]=Z[c].isna().astype(float)
    training = Z.iloc[tr]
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
    model.fit(Z.iloc[va], y[va])
    if not calibrated: model=pipe
    pv = model.predict_proba(Z.iloc[va])[:,1]
    pr, re, t = precision_recall_curve(y[va], pv)
    f2 = 5*pr[:-1]*re[:-1]/np.maximum(4*pr[:-1]+re[:-1], 1e-15)
    idx = np.lexsort((-pr[:-1], -re[:-1], -f2))[0]
    threshold = t[idx]
    p = model.predict_proba(Z.iloc[te])[:,1]
    return model, Z, p, threshold, tuning

out=root.parent/"outputs"/"source_review"
out.mkdir(exist_ok=True, parents=True)
excluded=["albumin_g_dl","ph","urea_mg_dl","alcohol_history"]
def execute():
    runs={}
    for name, args in {
      "revised":dict(excluded=excluded,tune=True),
      "no_temperature":dict(excluded=excluded+["temperature_c"]),
      "pattern_mask":dict(excluded=excluded,audit_mask=True),
      "no_five_vitals":dict(excluded=excluded+vitals),
      "coverage":dict(excluded=sorted(set(excluded)|set(X.columns[X.iloc[tr].notna().mean()<.50]))),
      "flags":dict(excluded=excluded,indicators=True),
      "no_calibration":dict(excluded=excluded,calibrated=False),
      "no_imaging":dict(excluded=excluded+["new_infiltrate_cxr","cavitation","pleural_effusion"]),
      "full_coverage": dict(excluded=sorted(set(excluded)|set(X.columns[X.notna().mean()<.50]))),
      "no_crp": dict(excluded=sorted(excluded+["crp_mg_l"])),
      "benchmark":dict(excluded=["albumin_g_dl"],leaf=16)
    }.items():
        model,Z,p,t,tuning=run(**args)
        if tuning: assert list(tuning['best_params'].values())==[4,10]
        print(name,assess(y[te],p,t),flush=True)
        runs[name]=(list(Z),p,t,tuning)
        if name=="revised":
            fitted = model,Z.iloc[te]
    X.notna().sum().to_csv(out/"coverage.csv")
    print("Repeated groups",duplicates)
    print("Testing",documented.sum(),y[documented].sum())
    print("Specimen flags",{c:int(binary(raw[c])[organism_1].sum()) for c in raw if "Organism 1" in c and "Sample" in c})
    return runs, fitted

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
runs,(model,Z)=execute()
Y,mask=y[te],documented[te]
def metrics(y,p,t):
    order=np.argsort(-p)
    a=y[order]
    end=np.r_[np.diff(p[order])!=0,True]
    tp=np.cumsum(a)[end]
    fp=np.cumsum(1-a)[end]
    ap=np.sum(np.diff(np.r_[0,tp])*tp/(tp+fp))/tp[-1]
    auc=np.trapezoid(np.r_[0,tp]/tp[-1],np.r_[0,fp]/fp[-1])
    pos=p>=t
    sen=pos[y==1].mean()
    spec=1-pos[y==0].mean()
    return [auc,ap,np.mean((p-y)**2),sen,spec,(sen+spec)/2,y[pos].mean() if pos.any() else np.nan]
rows=[]
for name,(features,p,t,tuning) in runs.items():
    for sub in [False,True] if name=="revised" else [False]:
        a,b=(Y[mask],p[mask]) if sub else (Y,p)
        label="tested" if sub else name
        point=metrics(a,b,t)
        m=assess(a,b,t)
        assert np.allclose(point[:5]+[point[-1]],[m[k] for k in ['roc_auc','average_precision','brier','sensitivity','specificity','precision']])
        rng=np.random.default_rng(42)
        samples=[i for i in rng.integers(len(a),size=(2000,len(a))) if 0<a[i].sum()<len(i)]
        vals=np.array([metrics(a[i],b[i],t) for i in samples])
        for metric,x,col in zip(['ROC AUC','Average precision','Brier score','Sensitivity','Specificity','Balanced accuracy','Precision'],point,vals.T):
            rows.append([label,len(features),t,metric,x,*np.nanquantile(col,[.025,.975]),np.isfinite(col).sum(),*m['counts_TN_FP_FN_TP']])
        if label=="revised":
            z=logit(b)
            v=[calibration(a[i],z[i]) for i in samples]
            print(calibration(a,z),np.quantile(v,[.025,.975],axis=0),b.mean(),np.quantile(b,[0,.25,.5,.75,1]),flush=True)
            pd.DataFrame([calibration(a,z),*np.quantile(v,[.025,.975],axis=0)],columns=['offset','slope'],index=['point','lower','upper']).to_csv(out/'calibration.csv')
pd.DataFrame(rows,columns='model inputs threshold metric point lower upper valid TN FP FN TP'.split()).to_csv(out/'metrics.csv',index=False)
(out/'settings.json').write_text(json.dumps({k:[v[0],v[2],v[3]] for k,v in runs.items()},indent=2))
p=runs['revised'][1]
assert np.array_equal(model.predict_proba(Z)[:,1],p)
df=pd.DataFrame({'p':p,'event':Y})
g=df.groupby(pd.qcut(p,5),observed=True).agg(mean=('p','mean'),rate=('event','mean'),n=('event','size'),events=('event','sum'))
g.to_csv(out/'bins.csv')
df.p.describe().to_csv(out/'distribution.csv')
fig,ax=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
ax[0].plot([0,.22],[0,.22],ls='--',color='#777777')
ax[0].scatter(g['mean'],g.rate,color='#00696b',s=55)
ax[0].set(xlabel='Mean predicted probability',ylabel='Observed proportion',xlim=(0,.22),ylim=(0,.22),title='a   Calibration by fifth')
ax[1].hist(p,bins=18,color='#225279',edgecolor='white')
ax[1].set(xlabel='Predicted probability',ylabel='Episodes',title='b   Test predictions')
for a in ax:a.spines[['top','right']].set_visible(False)
fig.savefig(out/'source.png',dpi=240)
fig.savefig(out/'source.pdf')
r=permutation_importance(model,Z,Y,scoring='average_precision',random_state=42,n_repeats=50,n_jobs=3)
pd.DataFrame(dict(feature=Z.columns,mean=r.importances_mean,sd=r.importances_std)).sort_values('mean',ascending=False).to_csv(out/'dependence.csv',index=False)
