# code/run_hybrid_aeeem.py
from pathlib import Path
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import matthews_corrcoef, roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import StackingClassifier

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except Exception as e:
    raise SystemExit("imblearn is required. Install with: pip install imbalanced-learn")

# xgboost is optional
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_raw"   # expects jdt_std.csv and lucene_std.csv here
OUT_CSV  = ROOT / "outputs" / "hybrid_results.csv"

LABEL_CANDS = {
    "label","bug","bugs","defect","defects","defective","buggy",
    "isdefective","is_defective","isbuggy","is_buggy"
}

# ---------- utilities ----------
def read_std_csv(name: str) -> pd.DataFrame:
    p = DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")
    df = pd.read_csv(p, sep=None, engine="python")
    if df.shape[1] == 1:  # semicolon-delimited fallback
        df = pd.read_csv(p, sep=";", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    # locate label
    lookup = {c.lower(): c for c in df.columns}
    lab = next((lookup[k] for k in LABEL_CANDS if k in lookup), None)
    if lab is None:
        raise ValueError(f"No label column in {name}")
    # numeric features only + label
    X = df.drop(columns=[lab], errors="ignore").select_dtypes(include=[np.number]).copy()
    y = (df[lab].astype(float) > 0).astype(int).values
    # impute medians
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    # drop constants
    nunique = X.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        X = X.drop(columns=const_cols)
    X["label"] = y
    return X

class CorrFilter(BaseEstimator, TransformerMixin):
    """Remove highly correlated features (|r| >= threshold)."""
    def __init__(self, threshold=0.90):
        self.threshold = threshold
        self.keep_cols_ = None
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop = [column for column in upper.columns if any(upper[column] >= self.threshold)]
        self.keep_cols_ = [c for c in df.columns if c not in drop]
        return self
    def transform(self, X):
        df = pd.DataFrame(X)
        return df[self.keep_cols_].values

def common_xy(src: pd.DataFrame, tgt: pd.DataFrame):
    srcX = src.drop(columns=["label"]).copy()
    tgtX = tgt.drop(columns=["label"]).copy()
    common = [c for c in srcX.columns if c in tgtX.columns]
    if not common:
        raise ValueError("No overlapping numeric features between datasets.")
    return srcX[common].values, src["label"].values, tgtX[common].values, tgt["label"].values, common

def gmean(y_true, y_pred):
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp+fn) else 0.0
    spec = tn / (tn + fp) if (tn+fp) else 0.0
    return np.sqrt(sens * spec)

def evaluate(model, X_train, y_train, X_test, y_test, desc, rows=1):
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    t1 = time.time()
    y_pred = model.predict(X_test)
    latency = (time.time() - t1) / max(len(X_test), 1)

    # probabilities (not all models expose predict_proba)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
        # normalize to [0,1] for AUC safety
        y_min, y_max = y_score.min(), y_score.max()
        y_score = (y_score - y_min) / (y_max - y_min) if y_max > y_min else np.zeros_like(y_score)
    else:
        y_score = np.zeros_like(y_pred, dtype=float)

    mcc = matthews_corrcoef(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_score) if len(np.unique(y_test)) > 1 else np.nan
    gm  = gmean(y_test, y_pred)

    return {
        "desc": desc,
        "MCC": mcc, "AUC": auc, "F1": f1, "GMean": gm,
        "TrainTime_s": train_time, "Latency_s_per_sample": latency
    }


def make_pipelines():
    # correlation filter + scaler + SMOTE
    base_steps = [
        ("corr", CorrFilter(0.90)),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("smote", SMOTE(random_state=42, k_neighbors=5))
    ]

    # Stacked Ensemble: RF + SVM (probability), meta LR
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, n_jobs=-1, random_state=42)
    svm = SVC(kernel="rbf", probability=True, C=1.0, gamma="scale", random_state=42)
    meta = LogisticRegression(max_iter=1000, n_jobs=None, solver="lbfgs", random_state=42)
    stack = StackingClassifier(
        estimators=[("rf", rf), ("svm", svm)],
        final_estimator=meta,
        stack_method="predict_proba",
        passthrough=False, n_jobs=-1
    )
    stack_pipe = ImbPipeline(steps=base_steps + [("clf", stack)])

    # XGBoost (optional)
    xgb_pipe = None
    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            objective="binary:logistic", random_state=42, n_jobs=-1, tree_method="hist"
        )
        xgb_pipe = ImbPipeline(steps=base_steps + [("clf", xgb)])

    return stack_pipe, xgb_pipe

def run_all():
    # load datasets
    jdt    = read_std_csv("jdt_std.csv")
    lucene = read_std_csv("lucene_std.csv")

    # WPDP for each
    pairs = [
        ("JDT (WPDP)",    jdt, jdt),
        ("LUCENE (WPDP)", lucene, lucene),
        ("CPDP JDT→LUCENE", jdt, lucene),
        ("CPDP LUCENE→JDT", lucene, jdt),
    ]

    rows = []
    stack_pipe, xgb_pipe = make_pipelines()

    for name, src_df, tgt_df in pairs:
        Xs, ys, Xt, yt, feats = common_xy(src_df, tgt_df)

        # Stacking (RF+SVM→LR)
        res = evaluate(stack_pipe, Xs, ys, Xt, yt, desc=f"{name} | Stacked(RF+SVM)->LR")
        rows.append(res)

        # XGBoost (if available)
        if xgb_pipe is not None:
            res2 = evaluate(xgb_pipe, Xs, ys, Xt, yt, desc=f"{name} | XGBoost")
            rows.append(res2)

    df = pd.DataFrame(rows)
    # append to results_summary.csv (create if missing)
    if OUT_CSV.exists():
        prev = pd.read_csv(OUT_CSV)
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(OUT_CSV, index=False)
    print("\n=== Hybrid experiment complete ===")
    print(df.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")

if __name__ == "__main__":
    run_all()
