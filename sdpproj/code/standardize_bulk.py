# code/standardize_bulk.py
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC  = ROOT / "data_raw_in"   # <-- your screenshot shows this at project root
DST  = ROOT / "data_raw"

SRC.mkdir(parents=True, exist_ok=True)
DST.mkdir(parents=True, exist_ok=True)

LABEL_CANDIDATES = {
    "label","bug","bugs","defect","defects","isdefective","is_defective","buggy","defective"
}
DROP_COL_SUBSTR = ["name","file","class","method","project","version","module","id","_id","component","package","path"]

def read_any(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.read_csv(path, sep=None, engine="python")

def to_binary_label(s: pd.Series) -> pd.Series:
    if np.issubdtype(s.dtype, np.number):
        return (s.astype(float) > 0).astype(int)
    t = s.astype(str).str.strip().str.lower()
    true_set  = {"1","true","yes","y","bug","buggy","defect","defective","defects"}
    false_set = {"0","false","no","n","clean","ok","none","nondefect","non-defect"}
    return t.map(lambda v: 1 if v in true_set else 0).astype(int)

def standardize(df: pd.DataFrame) -> pd.DataFrame:
    lc = {c.lower(): c for c in df.columns}
    lab = next((lc[c] for c in LABEL_CANDIDATES if c in lc), None)
    if lab is None:
        raise ValueError("No label column found")
    y = to_binary_label(df[lab])
    df = df.drop(columns=[lab])

    # drop obvious non-feature columns
    low = {c: c.lower() for c in df.columns}
    to_drop = [c for c in df.columns if any(k in low[c] for k in DROP_COL_SUBSTR)]
    df = df.drop(columns=to_drop, errors="ignore")

    # numeric only, impute NaNs, drop constants
    X = df.select_dtypes(include=[np.number]).copy()
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    nunique = X.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        X = X.drop(columns=const_cols)

    X["label"] = y.values
    if X["label"].nunique() < 2:
        raise ValueError("Only one class present after standardization")
    if X.isna().any().any():
        raise ValueError("NaNs remain after processing")
    return X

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

    ok=fail=0
    for p in files:
        try:
            df = read_any(p)
            df_std = standardize(df)
            out = DST / (p.stem + "_std.csv")
            df_std.to_csv(out, index=False)
            ok += 1
            print(f"✅ {p.name} -> {out.name}  (rows={len(df_std)}, feats={df_std.shape[1]-1})")
        except Exception as e:
            fail += 1
            print(f"⚠️  {p.name}: {e}")

    print(f"\nDone. Success: {ok}  Failed: {fail}. Outputs in {DST}")

if __name__ == "__main__":
    main()
