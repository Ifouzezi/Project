# code/prepare_datasets.py
from pathlib import Path
import pandas as pd
import numpy as np
import re
import sys

# Anchor to project root
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw"        # standardized CSVs live here (e.g., ant-1.4_std.csv)
TIDY_DIR = ROOT / "data_tidy"
TIDY_DIR.mkdir(parents=True, exist_ok=True)

LABEL_CANDS = {
    "label","bug","bugs","defect","defects","defective",
    "isdefective","is_defective","isbuggy","is_buggy","buggy"
}

def _read_csv(p: Path) -> pd.DataFrame:
    # Robust read: auto-detect separator; fall back to semicolon if needed
    try:
        df = pd.read_csv(p, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(p, sep=";", engine="python")
    if df.shape[1] == 1:
        df = pd.read_csv(p, sep=";", engine="python")
    return df

def _to_binary(y: pd.Series) -> pd.Series:
    if np.issubdtype(y.dtype, np.number):
        return (y.astype(float) > 0).astype(int)
    t = y.astype(str).str.strip().str.lower()
    return t.isin({"1","true","yes","y","bug","buggy","defect","defective","defects"}).astype(int)

def _split_name(stem: str):
    """ant-1.4_std -> ('ant','1.4'); jedit-4.0 -> ('jedit','4.0'); fallback version 'v1'."""
    s = stem.replace("_std", "")
    m = re.match(r"^([A-Za-z0-9_]+)-([0-9.]+)$", s)
    if m: return m.group(1), m.group(2)
    parts = s.split("-", 1)
    return (parts[0], parts[1] if len(parts) > 1 else "v1")

def _is_new_or_updated(src: Path, dst: Path) -> bool:
    """Return True if dst doesn't exist or src is newer than dst."""
    if not dst.exists():
        return True
    try:
        return src.stat().st_mtime > dst.stat().st_mtime
    except Exception:
        return True

def clean_one(path: Path) -> pd.DataFrame:
    df = _read_csv(path)
    # normalize headers
    df.columns = df.columns.astype(str).str.strip().str.lower()

    # find label
    lab = next((c for c in df.columns if c in LABEL_CANDS), None)
    if lab is None:
        raise ValueError(f"No defect/label column found in {path.name}")
    y = _to_binary(df[lab])

    # numeric features only
    X = df.drop(columns=[lab], errors="ignore").select_dtypes(include=["number"]).copy()

    # impute numeric NaNs and remove inf
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())

    # drop constant columns
    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    if const:
        X = X.drop(columns=const)

    # final checks
    X["label"] = y.values
    if X["label"].nunique() < 2:
        raise ValueError(f"Only one class present after processing: {path.name}")
    if X.isna().any().any():
        raise ValueError(f"NaNs remain after processing: {path.name}")
    return X

def main():
    # Allow optional CLI args to process only specific files
    #   e.g., python code/prepare_datasets.py ant-1.6_std.csv jdt_std.csv
    if len(sys.argv) > 1:
        wanted = {a.lower() for a in sys.argv[1:]}
        files = [p for p in RAW_DIR.glob("*.csv") if p.name.lower() in wanted]
    else:
        # default to standardized files only
        files = sorted(RAW_DIR.glob("*_std.csv"))

    if not files:
        raise FileNotFoundError(f"No CSVs found in {RAW_DIR}. Put your *_std.csv files there.")

    ok = skipped = fail = 0
    for p in files:
        project, version = _split_name(p.stem)
        out = TIDY_DIR / f"tidy_{project}_{version}.csv"

        if not _is_new_or_updated(p, out):
            skipped += 1
            print(f"⏩  Skipped (up-to-date): {p.name} -> {out.name}")
            continue

        try:
            df_tidy = clean_one(p)
            df_tidy.insert(0, "project", project)
            df_tidy.insert(1, "version", str(version))
            df_tidy.to_csv(out, index=False)
            ok += 1
            print(f"✅ Saved {out.name}  (rows={len(df_tidy)}, feats={df_tidy.shape[1]-3}+label)")
        except Exception as e:
            fail += 1
            print(f"⚠️  {p.name}: {e}")

    print(f"\nDone. Success: {ok}  Skipped: {skipped}  Failed: {fail}. Outputs in {TIDY_DIR}")

if __name__ == "__main__":
    main()
