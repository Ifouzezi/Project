# code/standardize_bulk.py
from pathlib import Path
import pandas as pd, numpy as np
import os
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
SRC  = ROOT / "data_raw_clean"   # raw CSVs go here
DST  = ROOT / "data_raw"      # standardized outputs go here

SRC.mkdir(parents=True, exist_ok=True)
DST.mkdir(parents=True, exist_ok=True)

LABEL_CANDIDATES = {
    "label","bug","bugs","defect","defects",
    "isdefective","is_defective","isbuggy","is_buggy","buggy","defective"
}
DROP_COL_SUBSTR = ["name","file","class","method","project","version","module","id","_id","component","package","path"]

def read_any(path: Path) -> pd.DataFrame:
    """
    Robust CSV reader:
    - Tries automatic delimiter detection
    - Falls back to semicolon if it collapses into a single column
    - Normalizes column names by stripping whitespace
    """
    # Try auto-detect
    df = pd.read_csv(path, sep=None, engine="python")
    if df.shape[1] == 1:  # likely a semicolon-delimited file
        df = pd.read_csv(path, sep=";", engine="python")

    # Drop empty-named columns and normalize headers
    cols = [c for c in df.columns if str(c).strip() != ""]
    df = df.loc[:, cols].copy()
    # keep original names for writing later, but build a normalized index for matching
    df.columns = [str(c) for c in df.columns]  # ensure string type
    return df

def to_binary_label(s: pd.Series) -> pd.Series:
    if np.issubdtype(s.dtype, np.number):
        return (s.astype(float) > 0).astype(int)
    t = s.astype(str).str.strip().str.lower()
    true_set  = {"1","true","yes","y","bug","buggy","defect","defective","defects"}
    false_set = {"0","false","no","n","clean","ok","none","nondefect","non-defect"}
    return t.map(lambda v: 1 if v in true_set else (0 if v in false_set else 0)).astype(int)

def standardize(df: pd.DataFrame) -> pd.DataFrame:
    # Build normalized -> raw name map (strip + lower)
    norm_to_raw = {c.strip().lower(): c for c in df.columns}

    # Find label
    lab_raw = next((norm_to_raw[c] for c in LABEL_CANDIDATES if c in norm_to_raw), None)
    if lab_raw is None:
        raise ValueError("No label column found")

    # Convert label and drop from features
    y = to_binary_label(df[lab_raw])
    df = df.drop(columns=[lab_raw])

    # Drop obvious non-feature columns (after normalizing names)
    low = {c: c.strip().lower() for c in df.columns}
    to_drop = [c for c in df.columns if any(k in low[c] for k in DROP_COL_SUBSTR)]
    if to_drop:
        df = df.drop(columns=to_drop, errors="ignore")

    # Numeric features only
    X = df.select_dtypes(include=[np.number]).copy()

    if X.shape[1] == 0:
        raise ValueError("No numeric features available after dropping non-feature columns")

    # Impute NaNs and drop constants
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    nunique = X.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        X = X.drop(columns=const_cols)

    # Final checks
    X["label"] = y.values
    if X["label"].nunique() < 2:
        raise ValueError("Only one class present after standardization")
    if X.isna().any().any():
        raise ValueError("NaNs remain after processing")
    return X

def is_new_or_updated(src: Path, dst: Path) -> bool:
    """Process only if output is missing or older than the source."""
    if not dst.exists():
        return True
    try:
        return src.stat().st_mtime > dst.stat().st_mtime
    except Exception:
        return True

def main():
    print(f"ROOT = {ROOT}")
    print(f"SRC  = {SRC}")
    print(f"DST  = {DST}")

    files = sorted(SRC.glob("*.csv"))
    print(f"Found {len(files)} CSV file(s) in {SRC}:")
    for p in files:
        print(" -", p.name)

    if not files:
        print("Nothing to process. Put your raw CSVs in data_raw_in/ and rerun.")
        return

    ok = fail = skipped = 0
    for p in files:
        out = DST / (p.stem + "_std.csv")
        if not is_new_or_updated(p, out):
            skipped += 1
            print(f"⏩  Skipped {p.name} (up-to-date)")
            continue

        try:
            df = read_any(p)
            # Re-assign normalized columns AFTER reading for downstream functions
            # (we keep original names for writing, but normalization happens in standardize)
            df_std = standardize(df)
            df_std.to_csv(out, index=False)
            ok += 1
            print(f"✅ {p.name} -> {out.name}  (rows={len(df_std)}, feats={df_std.shape[1]-1})")
        except Exception as e:
            fail += 1
            print(f"⚠️  {p.name}: {e}")

    print(f"\nDone. Success: {ok}  Skipped: {skipped}  Failed: {fail}. Outputs in {DST}")

if __name__ == "__main__":
    main()
