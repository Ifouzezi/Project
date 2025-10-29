# code/transfer_eval.py
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

# ---------- config ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_raw"   # expects *_std.csv files here (from standardize_bulk.py)

LABEL_CANDS = {
    "label","bug","bugs","defect","defects","defective",
    "isdefective","is_defective","isbuggy","is_buggy","buggy"
}
# ----------------------------

def read_any_csv(p: Path) -> pd.DataFrame:
    """Robust CSV reader with delimiter auto-detection (incl. semicolons)."""
    df = pd.read_csv(p, sep=None, engine="python")
    if df.shape[1] == 1:  # likely semicolon
        df = pd.read_csv(p, sep=";", engine="python")
    # normalize header names
    df.columns = [str(c).strip() for c in df.columns]
    return df

def find_label(df: pd.DataFrame) -> str:
    cols_norm = {c.lower(): c for c in df.columns}
    for k in LABEL_CANDS:
        if k in cols_norm:
            return cols_norm[k]
    raise ValueError("No label column found. Checked: " + ", ".join(sorted(LABEL_CANDS)))

def align_features(src: pd.DataFrame, tgt: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep numeric overlapping features only, in identical order."""
    srcX = src.drop(columns=[label_col], errors="ignore").select_dtypes(include=[np.number])
    tgtX = tgt.drop(columns=[label_col], errors="ignore").select_dtypes(include=[np.number])

    common = [c for c in srcX.columns if c in tgtX.columns]
    if not common:
        raise ValueError("No overlapping numeric features between source and target.")
    srcX = srcX[common].copy()
    tgtX = tgtX[common].copy()
    return srcX, tgtX

def metrics(y_true, y_pred, y_score):
    mcc = matthews_corrcoef(y_true, y_pred)
    # guard AUC if only one class present in target labels
    if len(np.unique(y_true)) < 2:
        auc = float("nan")
    else:
        auc = roc_auc_score(y_true, y_score)
    return mcc, auc

def pct_improve(new: float, base: float) -> float:
    if base == 0 or np.isnan(base) or np.isnan(new):
        return float("nan")
    return 100.0 * (new - base) / abs(base)

def run_eval(src_file: str, tgt_file: str):
    src_path = DATA_DIR / src_file
    tgt_path = DATA_DIR / tgt_file
    if not src_path.exists() or not tgt_path.exists():
        raise FileNotFoundError(f"Expected files in {DATA_DIR}:\n - {src_path.name}\n - {tgt_path.name}")

    # Load
    df_src = read_any_csv(src_path)
    df_tgt = read_any_csv(tgt_path)

    # Label
    lab_src = find_label(df_src)
    lab_tgt = find_label(df_tgt)

    # Align features
    Xs, Xt = align_features(df_src, df_tgt, lab_src)
    ys = (df_src[lab_src].astype(float) > 0).astype(int).values
    yt = (df_tgt[lab_tgt].astype(float) > 0).astype(int).values

    # ---------- Baseline RF (train on source, test on target) ----------
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(Xs, ys)
    pred_rf = rf.predict(Xt)
    proba_rf = rf.predict_proba(Xt)[:, 1]
    mcc_rf, auc_rf = metrics(yt, pred_rf, proba_rf)

    # ---------- Transfer Naïve Bayes (simple importance weighting) ----------
    scaler = StandardScaler().fit(Xs)        # fit on source
    Xs_s = scaler.transform(Xs)
    Xt_s = scaler.transform(Xt)

    # compute feature similarity weights from source->target means/variances
    s_mean, t_mean = Xs_s.mean(axis=0), Xt_s.mean(axis=0)
    s_std = Xs_s.std(axis=0) + 1e-6          # avoid div by zero
    feat_w = np.exp(-((s_mean - t_mean) ** 2) / (2 * (s_std ** 2)))

    # sample weights: higher for source samples closer to target mean
    dists = np.abs(Xs_s - t_mean)
    sw = 1.0 / (1.0 + dists.dot(feat_w))     # shape (n_src,)

    nb = GaussianNB()
    nb.fit(Xs_s, ys, sample_weight=sw)

    pred_nb = nb.predict(Xt_s)
    proba_nb = nb.predict_proba(Xt_s)[:, 1]
    mcc_nb, auc_nb = metrics(yt, pred_nb, proba_nb)

    # ---------- Report ----------
    print("\n=== Transfer Evaluation (Train on SOURCE, Test on TARGET) ===")
    print(f"SOURCE: {src_path.name} | TARGET: {tgt_path.name}")
    print("\nMetrics:")
    print(f"  Baseline RF        ->  MCC: {mcc_rf:.4f}  |  AUC: {auc_rf:.4f}")
    print(f"  Transfer NaiveBayes -> MCC: {mcc_nb:.4f}  |  AUC: {auc_nb:.4f}")

    print("\n% Improvement (TNB vs RF):")
    print(f"  MCC: {pct_improve(mcc_nb, mcc_rf):.2f}%")
    print(f"  AUC: {pct_improve(auc_nb, auc_rf):.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-project transfer evaluation (RF baseline vs TNB).")
    parser.add_argument("--source", default="ant-1.6_std.csv",
                        help="Source (training) file in data_raw (default: ant-1.6_std.csv)")
    parser.add_argument("--target", default="ivy-1.4_std.csv",
                        help="Target (testing) file in data_raw (default: ivy-1.4_std.csv)")
    args = parser.parse_args()
    run_eval(args.source, args.target)
