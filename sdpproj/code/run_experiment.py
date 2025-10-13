# code/run_experiment.py
import os, time, json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    matthews_corrcoef, roc_auc_score, f1_score, precision_score,
    recall_score, confusion_matrix
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, SelectKBest, f_classif

from imblearn.over_sampling import SMOTE

import shap
import matplotlib.pyplot as plt

# ------------ PROJECT PATHS ------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_raw"                 # we'll run ALL *_std.csv here
CONFIG_FILE = ROOT / "configs" / "eval_matrix.csv"
OUT_ROOT = ROOT / "outputs"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

LONG_OUT = OUT_ROOT / "results_long.csv"     # global long log (appended)
TEST_SIZE = 0.30
# ---------------------------------------


# ============== UTILITIES ==============
def load_data(path: Path):
    df = pd.read_csv(path)
    assert "label" in df.columns, f"{path.name} must contain a 'label' column (1/0)"
    feat_names = [c for c in df.columns if c not in ["id", "label", "project", "version"]]
    X = df[feat_names].select_dtypes(include=[np.number])
    y = df["label"].astype(int).values
    return X, y, feat_names

def compute_metrics(y_true, y_prob, y_pred):
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = np.nan
    mcc = matthews_corrcoef(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, zero_division=0)
    prec= precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn+fp)>0 else 0
    gmean = (rec * specificity) ** 0.5
    return dict(mcc=mcc, auc=auc, f1=f1, precision=prec, recall=rec, gmean=gmean)

def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Clean","Defect"]); ax.set_yticklabels(["Clean","Defect"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def shap_plot(model, X_train, X_test, feat_names, out_path):
    try:
        if hasattr(model, "estimators_"):  # tree ensembles
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test)
            sv = shap_values[1] if isinstance(shap_values, list) else shap_values
            shap.summary_plot(sv, features=X_test, feature_names=feat_names, show=False)
            plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
    except Exception as e:
        print(f"[WARN] SHAP plot failed: {e}")

def drop_high_corr(X_df, thresh=0.95):
    corr = X_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > thresh)]
    return X_df.drop(columns=to_drop), [c for c in X_df.columns if c not in to_drop]

def apply_feature_method(method, model_for_wrapper, X_train_df, y_train, X_test_df, k_default=10):
    if method in (None, "", "none"):
        return X_train_df.values, X_test_df.values, list(X_train_df.columns)
    if method in ("filter_corr", "filter"):
        Xtr_f, keep = drop_high_corr(X_train_df, thresh=0.95)
        Xte_f = X_test_df[keep]
        return Xtr_f.values, Xte_f.values, keep
    if method in ("wrapper_rfe", "rfe"):
        k = min(k_default, X_train_df.shape[1])
        rfe = RFE(estimator=model_for_wrapper, n_features_to_select=k, step=1)
        rfe.fit(X_train_df.values, y_train)
        keep = list(X_train_df.columns[rfe.support_])
        return X_train_df[keep].values, X_test_df[keep].values, keep
    if method == "pca":
        k = min(10, X_train_df.shape[1])
        pca = PCA(n_components=k, random_state=0)
        Xtr = pca.fit_transform(X_train_df.values)
        Xte = pca.transform(X_test_df.values)
        names = [f"pca_{i+1}" for i in range(Xtr.shape[1])]
        return Xtr, Xte, names
    if method == "selectkbest":
        k = min(10, X_train_df.shape[1])
        skb = SelectKBest(score_func=f_classif, k=k).fit(X_train_df.values, y_train)
        keep_mask = skb.get_support()
        keep = list(X_train_df.columns[keep_mask])
        return X_train_df[keep].values, X_test_df[keep].values, keep
    return X_train_df.values, X_test_df.values, list(X_train_df.columns)

def make_model(name, seed):
    n = name.lower()
    if n in ("rf", "randomforest", "random_forest"):
        return RandomForestClassifier(n_estimators=200, random_state=seed)
    if n in ("svm_rbf", "svm"):
        return SVC(C=10, kernel="rbf", probability=True, random_state=seed)
    if n in ("lr", "logreg", "logistic"):
        return LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)
    # optional extras
    try:
        import xgboost as xgb
        if n in ("xgb", "xgboost"):
            return xgb.XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                subsample=0.9, colsample_bytree=0.9, random_state=seed,
                eval_metric="logloss"
            )
    except Exception:
        pass
    try:
        import lightgbm as lgb
        if n in ("lgbm", "lightgbm"):
            return lgb.LGBMClassifier(n_estimators=400, num_leaves=31, min_data_in_leaf=5,
                                      feature_fraction=1.0, random_state=seed)
    except Exception:
        pass
    return RandomForestClassifier(n_estimators=200, random_state=seed)

def stratified_kfold_indices(X, y, k, seed):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(X, y))

def format_mean_sd(a):
    a = np.asarray(a, dtype=float)
    return f"{np.nanmean(a):.3f} ± {np.nanstd(a, ddof=1):.3f}"

def append_long(rows: list[dict]):
    """Append rows to outputs/results_long.csv with header handling."""
    df = pd.DataFrame(rows)
    if df.empty:
        return
    header = not LONG_OUT.exists()
    df.to_csv(LONG_OUT, mode="a", index=False, header=header)
# ======================================


def run_one_config(cfg_row, data_path: Path):
    """
    Runs ONE configuration on ONE dataset file.
    """
    dataset_name = data_path.stem

    cfg = {k: cfg_row[k] for k in cfg_row.index}
    run_id = int(cfg.get("id"))
    seed_start = int(cfg.get("seed_start", 0))
    n_repeats = int(cfg.get("n_repeats", 10))
    cv = str(cfg.get("cv", "kfold")).lower()
    k = int(cfg.get("k", 5))

    setting = str(cfg.get("setting", "WPDP"))
    resampling = str(cfg.get("resampling", "none")).lower()
    feat_method = str(cfg.get("feature_method", "none")).lower()
    model_name = str(cfg.get("model", "rf")).lower()
    xai = str(cfg.get("xai", "shap")).lower()
    scaler_flag = str(cfg.get("scaler", "standard")).lower() == "standard"

    out_dir = OUT_ROOT / dataset_name / f"run_{run_id:03d}_{model_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load data ----
    X_df_full, y_full, orig_feats = load_data(data_path)

    # containers
    all_mcc, all_auc, all_f1, all_g, all_time, all_latency = [], [], [], [], [], []
    long_rows = []

    # artifacts from last fold
    last_y_te = last_y_pred = None
    last_model = None
    last_feat_names = None
    last_X_tr = last_X_te = None

    for r in range(n_repeats):
        seed_r = seed_start + r

        if cv == "kfold":
            splits = stratified_kfold_indices(X_df_full.values, y_full, k=k, seed=seed_r)
            fold_counter = 0
            for train_idx, test_idx in splits:
                fold_counter += 1
                X_tr_df = X_df_full.iloc[train_idx].copy()
                X_te_df = X_df_full.iloc[test_idx].copy()
                y_tr = y_full[train_idx]
                y_te = y_full[test_idx]

                if scaler_flag:
                    scaler = StandardScaler().fit(X_tr_df)
                    X_tr_df = pd.DataFrame(scaler.transform(X_tr_df), columns=X_df_full.columns)
                    X_te_df  = pd.DataFrame(scaler.transform(X_te_df),  columns=X_df_full.columns)

                wrapper_base = RandomForestClassifier(n_estimators=150, random_state=seed_r)
                X_tr, X_te, feat_names = apply_feature_method(
                    feat_method, wrapper_base, X_tr_df, y_tr, X_te_df
                )

                if resampling == "smote":
                    sm = SMOTE(random_state=seed_r, k_neighbors=5)
                    X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

                model = make_model(model_name, seed_r)

                t0 = time.time()
                model.fit(X_tr, y_tr)
                train_time = time.time() - t0

                t1 = time.time()
                y_pred = model.predict(X_te)
                infer_time = time.time() - t1
                latency = infer_time / max(len(y_te), 1)

                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_te)[:, 1]
                elif hasattr(model, "decision_function"):
                    d = model.decision_function(X_te)
                    y_prob = (d - d.min()) / (d.max() - d.min() + 1e-9)
                else:
                    y_prob = np.zeros_like(y_te, dtype=float)

                m = compute_metrics(y_te, y_prob, y_pred)
                all_mcc.append(m["mcc"]); all_auc.append(m["auc"])
                all_f1.append(m["f1"]);   all_g.append(m["gmean"])
                all_time.append(train_time); all_latency.append(latency)

                long_rows.append({
                    "dataset": dataset_name,
                    "id": run_id,
                    "setting": setting,
                    "resampling": resampling,
                    "feature_method": feat_method,
                    "model": model_name,
                    "xai": xai,
                    "scaler": "standard" if scaler_flag else "none",
                    "repeat": r,
                    "fold": fold_counter,
                    "seed": seed_r,
                    "MCC": m["mcc"],
                    "AUC": m["auc"],
                    "F1": m["f1"],
                    "GMean": m["gmean"],
                    "TrainTime": train_time,
                    "Latency": latency,
                })

                last_y_te, last_y_pred = y_te, y_pred
                last_model = model
                last_feat_names = feat_names
                last_X_tr, last_X_te = X_tr, X_te

        else:
            # HOLDOUT
            X_tr_df, X_te_df, y_tr, y_te = train_test_split(
                X_df_full, y_full, test_size=TEST_SIZE, stratify=y_full, random_state=seed_r
            )

            if scaler_flag:
                scaler = StandardScaler().fit(X_tr_df)
                X_tr_df = pd.DataFrame(scaler.transform(X_tr_df), columns=X_df_full.columns)
                X_te_df = pd.DataFrame(scaler.transform(X_te_df), columns=X_df_full.columns)

            wrapper_base = RandomForestClassifier(n_estimators=150, random_state=seed_r)
            X_tr, X_te, feat_names = apply_feature_method(
                feat_method, wrapper_base, X_tr_df, y_tr, X_te_df
            )

            if resampling == "smote":
                sm = SMOTE(random_state=seed_r, k_neighbors=5)
                X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

            model = make_model(model_name, seed_r)

            t0 = time.time()
            model.fit(X_tr, y_tr)
            train_time = time.time() - t0

            t1 = time.time()
            y_pred = model.predict(X_te)
            infer_time = time.time() - t1
            latency = infer_time / max(len(y_te), 1)

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_te)[:, 1]
            elif hasattr(model, "decision_function"):
                d = model.decision_function(X_te)
                y_prob = (d - d.min()) / (d.max() - d.min() + 1e-9)
            else:
                y_prob = np.zeros_like(y_te, dtype=float)

            m = compute_metrics(y_te, y_prob, y_pred)
            all_mcc.append(m["mcc"]); all_auc.append(m["auc"])
            all_f1.append(m["f1"]);   all_g.append(m["gmean"])
            all_time.append(train_time); all_latency.append(latency)

            long_rows.append({
                "dataset": dataset_name,
                "id": run_id,
                "setting": setting,
                "resampling": resampling,
                "feature_method": feat_method,
                "model": model_name,
                "xai": xai,
                "scaler": "standard" if scaler_flag else "none",
                "repeat": r,
                "fold": 1,
                "seed": seed_r,
                "MCC": m["mcc"],
                "AUC": m["auc"],
                "F1": m["f1"],
                "GMean": m["gmean"],
                "TrainTime": train_time,
                "Latency": latency,
            })

            last_y_te, last_y_pred = y_te, y_pred
            last_model = model
            last_feat_names = feat_names
            last_X_tr, last_X_te = X_tr, X_te

    # aggregate mean±sd
    agg = {
        "dataset": dataset_name,
        "id": run_id, "setting": setting, "resampling": resampling,
        "feature_method": feat_method, "model": model_name, "xai": xai,
        "scaler": "standard" if scaler_flag else "none",
        "MCC": format_mean_sd(all_mcc),
        "AUC": format_mean_sd(all_auc),
        "F1": format_mean_sd(all_f1),
        "GMean": format_mean_sd(all_g),
        "TrainTime(s)": format_mean_sd(all_time),
        "Latency(s/sample)": format_mean_sd(all_latency),
        "n_repeats": n_repeats, "cv": cv, "k": k
    }

    # artifacts
    if last_y_te is not None and last_y_pred is not None:
        plot_confusion(last_y_te, last_y_pred, f"Confusion: {model_name}", out_dir / "confusion.png")
    if xai == "shap" and last_model is not None and hasattr(last_model, "estimators_"):
        shap_plot(last_model, last_X_tr, last_X_te, last_feat_names, out_dir / "shap.png")

    # append long rows once per config
    append_long(long_rows)

    # save config used
    (out_dir / "config.json").write_text(json.dumps(agg, indent=2))
    return agg


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    if not Path(CONFIG_FILE).exists():
        raise FileNotFoundError(
            f"Config file not found: {CONFIG_FILE}. "
            "Add eval_matrix.csv with columns like: "
            "[id,setting,resampling,feature_method,model,xai,scaler, seed_start,n_repeats,cv,k]"
        )
    schedule = pd.read_csv(CONFIG_FILE)

    data_files = sorted(DATA_DIR.glob("*_std.csv"))
    if not data_files:
        raise FileNotFoundError(f"No *_std.csv found in {DATA_DIR}. Run your standardization step first.")

    all_rows = []
    for data_path in data_files:
        print(f"\n=== DATASET: {data_path.name} ===")
        for _, row in schedule.iterrows():
            print(f"▶ id={row['id']} model={row['model']} resampling={row['resampling']} "
                  f"feat={row['feature_method']} setting={row.get('setting','WPDP')} cv={row.get('cv','kfold')}")
            res = run_one_config(row, data_path)
            all_rows.append(res)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_ROOT / "results_summary.csv", index=False)

    keep_cols = ["dataset","id","setting","resampling","feature_method","model","xai","scaler",
                 "MCC","AUC","F1","GMean","TrainTime(s)","Latency(s/sample)","n_repeats","cv","k"]
    table41c = df[keep_cols].sort_values(["dataset","MCC","AUC"], ascending=[True, False, False])
    table41c.to_csv(OUT_ROOT / "table_4_1c.csv", index=False)
    print("✅ Table 4.1c written to outputs/table_4_1c.csv")

if __name__ == "__main__":
    main()
