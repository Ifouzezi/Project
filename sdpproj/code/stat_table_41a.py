from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TIDY = ROOT / "data_tidy"
OUT  = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

def summarize_file(p: Path):
    df = pd.read_csv(p)
    assert {"project","version","label"}.issubset(df.columns), f"{p.name} missing columns"
    n_modules = len(df)
    pct_def = 100.0 * df["label"].mean()
    # numeric features only (exclude metadata + label)
    feature_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in {"label"}   # project/version are non-numeric in tidy; safe guard anyway
    ]
    n_features = len([c for c in feature_cols if c not in {"label"}])
    project = str(df["project"].iloc[0])
    version = str(df["version"].iloc[0])
    name = f"{project}-{version}"
    return dict(dataset=name, project=project, version=version,
                modules=n_modules, pct_defective=round(pct_def,2),
                n_features=n_features)

def main():
    files = sorted(TIDY.glob("tidy_*.csv"))
    if not files:
        raise SystemExit(f"No tidy files in {TIDY}")

    rows = [summarize_file(p) for p in files]
    table = pd.DataFrame(rows).sort_values(["project","version"])
    table.to_csv(OUT / "table_4_1a.csv", index=False)
    print("✅ Saved outputs/table_4_1a.csv")

    # Figure 4.1a: class distribution bar chart
    labels = []
    values = []
    for p in files:
        df = pd.read_csv(p, usecols=["project","version","label"])
        name = f"{df['project'].iloc[0]}-{df['version'].iloc[0]}"
        labels.append(name)
        values.append(100.0 * df["label"].mean())

    plt.figure()
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=45, ha="right")
    plt.ylabel("% defective")
    plt.title("Class imbalance per dataset")
    plt.tight_layout()
    fig_path = OUT / "fig_4_1a_class_distribution.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"✅ Saved {fig_path}")

if __name__ == "__main__":
    main()
