# code/plot_mean_mcc.py
"""
Generates Figure 4.X: Mean MCC per Model Across Datasets
=========================================================
Reads results_summaryall.csv and produces a bar chart showing
mean MCC ± standard deviation for each model.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------
# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "outputs" / "results_summaryall.csv"
OUT_FIG = ROOT / "outputs" / "fig_mean_mcc.png"
# ------------------------------------------------------------------

# Load dataset
df = pd.read_csv(DATA_PATH)

# Clean up model names if needed
df["model"] = df["model"].str.upper().replace({
    "RF": "Random Forest",
    "SVM": "Support Vector Machine",
    "LR": "Logistic Regression",
    "XGB": "XGBoost",
    "STACKED": "Stacked Hybrid"
}, regex=True)

# Ensure MCC column is numeric (strip ± and convert)
def parse_metric(val):
    if isinstance(val, str) and "±" in val:
        mean = float(val.split("±")[0].strip())
        std = float(val.split("±")[1].strip())
        return mean, std
    try:
        return float(val), 0.0
    except Exception:
        return np.nan, 0.0

mcc_vals = df["MCC"].apply(parse_metric)
df["MCC_mean"] = mcc_vals.apply(lambda x: x[0])
df["MCC_std"] = mcc_vals.apply(lambda x: x[1])

# Aggregate mean and std by model
summary = (
    df.groupby("model")[["MCC_mean", "MCC_std"]]
    .agg({"MCC_mean": "mean", "MCC_std": "mean"})
    .sort_values("MCC_mean", ascending=False)
    .reset_index()
)

# ------------------------------------------------------------------
# Plot
plt.figure(figsize=(8, 5))
bars = plt.bar(
    summary["model"],
    summary["MCC_mean"],
    yerr=summary["MCC_std"],
    capsize=5,
    color="#4B9CD3",
    edgecolor="black"
)

plt.ylabel("Mean MCC ± SD", fontsize=11)
plt.xlabel("Model", fontsize=11)
plt.xticks(rotation=20, ha="right")
plt.ylim(0, 1.0)
plt.grid(axis="y", linestyle="--", alpha=0.6)

# Annotate bars with MCC values
for bar, mean in zip(bars, summary["MCC_mean"]):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.015,
        f"{mean:.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold"
    )

plt.tight_layout()
plt.savefig(OUT_FIG, dpi=300)
plt.close()

print(f"✅ Figure saved to: {OUT_FIG}")
