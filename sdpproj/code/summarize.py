# code/summarize_compact.py
from pathlib import Path
import pandas as pd, numpy as np, re

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs"

t41c = pd.read_csv(OUT / "table_4_1c.csv")          # per-pipeline mean±sd (already produced)
t41d = (OUT / "table_4_1d.csv")
t41d = pd.read_csv(t41d) if t41d.exists() else pd.DataFrame()

def mean_from_pm(s):
    # parse "0.732 ± 0.045" -> 0.732 ; robust if just a number
    if pd.isna(s): return np.nan
    m = re.match(r"\s*([-+]?\d*\.?\d+)", str(s))
    return float(m.group(1)) if m else np.nan

for col in ["MCC","AUC","F1","GMean","TrainTime(s)","Latency(s/sample)"]:
    t41c[col+"_mean"] = t41c[col].map(mean_from_pm)

# 1) Top pipeline per dataset (by MCC; ties broken by AUC)
t = t41c.sort_values(["dataset","MCC_mean","AUC_mean"], ascending=[True, False, False])
top_per_ds = (t.groupby("dataset", as_index=False)
                .first()[["dataset","model","resampling","feature_method","MCC_mean","AUC_mean","TrainTime(s)_mean"]])
top_per_ds.to_csv(OUT / "summary_top_per_dataset.csv", index=False)

# 2) Overall ranking (average MCC over datasets)
cols_id = ["model","resampling","feature_method"]
overall = (t41c.groupby(cols_id, as_index=False)["MCC_mean","AUC_mean","TrainTime(s)_mean","Latency(s/sample)_mean"]
           .mean(numeric_only=True))
overall["rank_MCC"] = overall["MCC_mean"].rank(ascending=False, method="dense")
overall = overall.sort_values("rank_MCC")
overall.to_csv(OUT / "summary_overall_best.csv", index=False)

# 3) Efficiency snapshot (model-level)
eff = (t41c.groupby("model", as_index=False)[["TrainTime(s)_mean","Latency(s/sample)_mean"]]
       .mean(numeric_only=True))
eff = eff.sort_values("TrainTime(s)_mean")
eff.to_csv(OUT / "summary_efficiency.csv", index=False)

# 4) Significant findings matrix (from Table 4.1d, if present)
sig = pd.DataFrame()
if not t41d.empty:
    # Expect columns like: metric, group, A, B, p_adj, cliffs_delta (your stat_tests.py writes these)
    cols = {c.lower(): c for c in t41d.columns}
    need = [cols.get(x) for x in ["metric","a","b","p_adj","cliff","cliffs_delta","delta"] if cols.get(x)]
    if need:
        pcol = cols.get("p_adj") or cols.get("p-value") or need[-1]
        dcol = cols.get("cliffs_delta") or cols.get("delta") or cols.get("cliff")
        metric_col = cols.get("metric")
        A = cols.get("a") or cols.get("A") or "A"
        B = cols.get("b") or cols.get("B") or "B"
        sig = t41d.copy()
        sig = sig.rename(columns={pcol:"p_adj", dcol:"delta", A:"A", B:"B", metric_col:"metric"})
        sig = sig[sig["p_adj"] <= 0.05].copy()
        # effect size label
        def d_label(d):
            d = abs(float(d))
            return "negligible" if d<0.147 else ("small" if d<0.33 else ("medium" if d<0.474 else "large"))
        sig["effect"] = sig["delta"].map(d_label)
        sig = sig[["metric","A","B","p_adj","delta","effect"]].sort_values(["metric","p_adj"])
        sig.to_csv(OUT / "summary_significant_findings.csv", index=False)

print("Wrote:")
print(" - outputs/summary_top_per_dataset.csv")
print(" - outputs/summary_overall_best.csv")
print(" - outputs/summary_efficiency.csv")
if not sig.empty:
    print(" - outputs/summary_significant_findings.csv")
else:
    print(" - (no significant findings file because table_4_1d.csv not found or no p<=0.05)")
