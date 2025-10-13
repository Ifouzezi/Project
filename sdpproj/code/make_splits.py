# code/make_splits.py
import os, json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_tidy"
SPLIT_DIR = ROOT / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE = 0.3  # used only when we don't have multiple versions

def save_split(name, train_idx, test_idx, meta):
    out = {
        "name": name,
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "meta": meta
    }
    (SPLIT_DIR / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(f"✅ wrote splits/{name}.json  (train={len(train_idx)}, test={len(test_idx)})")

def wpdp_for_project(tidy_path: Path):
    df = pd.read_csv(tidy_path)
    assert {"project","version","label"}.issubset(df.columns), "tidy file must have project, version, label"
    project = df["project"].iloc[0]

    # If multiple versions exist → temporal WPDP (train = all older, test = newest)
    versions = list(df["version"].astype(str).unique())
    versions.sort()
    if len(versions) >= 2:
        test_ver = versions[-1]
        train_idx = df.index[df["version"].astype(str) != test_ver]
        test_idx  = df.index[df["version"].astype(str) == test_ver]
        save_split(f"wpdp_{project}_trainOld_test{test_ver}",
                   train_idx, test_idx,
                   {"project": project, "type": "WPDP", "train_versions": versions[:-1], "test_version": test_ver})
    else:
        # Fallback: single version → use stratified 70/30 split
        train_idx, test_idx = train_test_split(
            df.index, test_size=TEST_SIZE, stratify=df["label"], random_state=RANDOM_SEED
        )
        save_split(f"wpdp_{project}_strat7030",
                   pd.Index(train_idx), pd.Index(test_idx),
                   {"project": project, "type": "WPDP", "mode": "stratified_70_30"})

def cpdp_between_projects(src_tidy: Path, tgt_tidy: Path):
    df_src = pd.read_csv(src_tidy)
    df_tgt = pd.read_csv(tgt_tidy)
    src = df_src["project"].iloc[0]
    tgt = df_tgt["project"].iloc[0]
    # CPDP = use ALL source rows for training, ALL target rows for test
    train_idx = pd.RangeIndex(start=0, stop=len(df_src), step=1)
    test_idx  = pd.RangeIndex(start=0, stop=len(df_tgt), step=1)
    save_split(f"cpdp_{src}_to_{tgt}",
               pd.Index(train_idx), pd.Index(test_idx),
               {"type": "CPDP", "source": src, "target": tgt})

def main():
    # make WPDP for every tidy_*.csv
    tidy_files = sorted(DATA_DIR.glob("tidy_*.csv"))
    for tp in tidy_files:
        wpdp_for_project(tp)

    # CPDP examples: if you have ≥2 tidy datasets, generate all pairs
    if len(tidy_files) >= 2:
        for i in range(len(tidy_files)):
            for j in range(len(tidy_files)):
                if i == j: continue
                cpdp_between_projects(tidy_files[i], tidy_files[j])
    else:
        print("ℹ️ Only one dataset found; CPDP pairs will be generated once you add another tidy_*.csv.")

if __name__ == "__main__":
    main()
