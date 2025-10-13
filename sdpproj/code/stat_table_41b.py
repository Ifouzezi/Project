# code/stat_table_41b.py
from pathlib import Path
import json
import pandas as pd
import numpy as np

# anchor paths to project root
ROOT = Path(__file__).resolve().parents[1]
DATA_TIDY = ROOT / "data_tidy"
SPLITS = ROOT / "splits"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT / "table_4_1b.csv"

def pct_def(y):
    y = np.asarray(y)
    return round(100.0 * (y == 1).sum() / max(len(y), 1), 2)

def load_tidy(project_name: str) -> pd.DataFrame:
    # expects files like data_tidy/tidy_<project>.csv
    p = DATA_TIDY / f"tidy_{project_name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}.")
    df = pd.read_csv(p)
    if "label" not in df.columns:
        raise ValueError(f"{p} must contain a 'label' column (0/1).")
    return df

def summarize_wpdp(split, meta):
    proj = meta.get("project")
    df = load_tidy(proj)
    y = df["label"].values

    tr = split["train_idx"]
    te = split["test_idx"]
    ytr = y[tr]
    yte = y[te]

    return {
        "name": split["name"],
        "type": "WPDP",
        "project": proj,
        "train_versions": ",".join(meta.get("train_versions", [])) if "train_versions" in meta else "",
        "test_version": meta.get("test_version", meta.get("mode","")),
        "n_train": len(tr),
        "n_test": len(te),
        "pct_defective_train": pct_def(ytr),
        "pct_defective_test": pct_def(yte),
    }

def summarize_cpdp(split, meta):
    src = meta.get("source")
    tgt = meta.get("target")
    df_src = load_tidy(src)
    df_tgt = load_tidy(tgt)
    ytr = df_src["label"].values[split["train_idx"]]
    yte = df_tgt["label"].values[split["test_idx"]]

    return {
        "name": split["name"],
        "type": "CPDP",
        "source": src,
        "target": tgt,
        "n_train": len(ytr),
        "n_test": len(yte),
        "pct_defective_train": pct_def(ytr),
        "pct_defective_test": pct_def(yte),
    }

def main():
    if not SPLITS.exists():
        raise FileNotFoundError(f"Missing splits directory: {SPLITS}. Run code/make_splits.py first.")

    rows = []
    for f in sorted(SPLITS.glob("*.json")):
        data = json.loads(f.read_text())
        meta = data.get("meta", {})
        name = data.get("name", f.stem)
        split = {
            "name": name,
            "train_idx": data["train_idx"],
            "test_idx": data["test_idx"],
        }
        if meta.get("type") == "WPDP":
            rows.append(summarize_wpdp(split, meta))
        elif meta.get("type") == "CPDP":
            rows.append(summarize_cpdp(split, meta))
        else:
            # if missing type, treat as WPDP fallback
            rows.append(summarize_wpdp(split, meta))

    if not rows:
        raise RuntimeError(f"No split JSONs found in {SPLITS}. Run code/make_splits.py first.")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"✅ wrote {OUT_CSV}")

if __name__ == "__main__":
    main()
