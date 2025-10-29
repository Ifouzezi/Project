# code/plot_fig_4_1.py
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TIDY_DIR = ROOT / "data_tidy"      # created by prepare_datasets.py
OUT_DIR  = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_all():
    rows = []
    for p in sorted(TIDY_DIR.glob("*.csv")):
        df = pd.read_csv(p)
        # expect columns: project, version, ... , label
        if not {"project","version","label"}.issubset(df.columns):
            continue
        key = f"{str(df['project'].iloc[0]).upper()}-{str(df['version'].iloc[0])}"
        n = len(df)
        d = int(df["label"].sum())
        rows.append({"dataset": key, "n": n, "defective": d, "clean": n - d,
                     "pct_defective": 100 * d / n})
    return pd.DataFrame(rows).sort_values("dataset")

def make_plot(summ: pd.DataFrame):
    # stacked bar: clean vs defective counts, plus % labels above bars
    x = np.arange(len(summ))
    width = 0.6

    fig, ax = plt.subplots(figsize=(max(8, len(summ)*0.8), 5))
    p1 = ax.bar(x, summ["clean"], width, label="Clean")
    p2 = ax.bar(x, summ["defective"], width, bottom=summ["clean"], label="Defective")

    ax.set_xticks(x)
    ax.set_xticklabels(summ["dataset"], rotation=45, ha="right")
    ax.set_ylabel("Module count")
    ax.set_title("Figure 4.1: Class imbalance across datasets (Clean vs Defective)")
    ax.legend(loc="upper right")

    # annotate % defective above each bar
    for i, pct in enumerate(summ["pct_defective"]):
        ax.text(x[i], summ["clean"].iloc[i] + summ["defective"].iloc[i] + max(summ["n"])*0.01,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_png = OUT_DIR / "fig_4_1_class_imbalance.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png

def main():
    summ = load_all()
    if summ.empty:
        raise SystemExit(f"No tidy CSVs found in {TIDY_DIR}. Run prepare_datasets.py first.")
    # also save the table used for the figure
    summ.to_csv(OUT_DIR / "table_4_1_class_imbalance.csv", index=False)
    out = make_plot(summ)
    print(f"✅ Updated Figure 4.1 written to {out}")
    print(f"✅ Summary table written to outputs/table_4_1_class_imbalance.csv")

if __name__ == "__main__":
    main()
