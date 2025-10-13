# code/stat_tests.py
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import wilcoxon, friedmanchisquare

# ---------- Paths anchored to project root ----------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
LONG_FILE = OUT_DIR / "results_long.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
METRICS = ["MCC", "AUC", "F1", "GMean"]

def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.size == 0 or y.size == 0:
        return np.nan
    diffs = x.reshape(-1,1) - y.reshape(1,-1)
    return np.sign(diffs).sum() / (x.size * y.size)

def load_long():
    if not LONG_FILE.exists():
        raise FileNotFoundError(f"Missing {LONG_FILE}. Run run_experiment.py first.")
    df = pd.read_csv(LONG_FILE)
    required = {"setting","resampling","feature_method","model","repeat","fold","MCC","AUC","F1","GMean"}
    miss = required - set(df.columns)
    if miss:
        raise ValueError(f"results_long.csv missing columns: {miss}")
    # block = same split/repeat across pipelines
    df["block_id"] = df[["setting","repeat","fold"]].astype(str).agg("|".join, axis=1)
    return df

def holm_correction(df):
    if df.empty:
        return df.assign(p_adj=[])
    out = []
    for metric, g in df.groupby("metric", as_index=False):
        g = g.sort_values("p_raw").reset_index(drop=True)
        m = len(g)
        # Holm step-down
        adj = []
        running_max = 0.0
        for i, p in enumerate(g["p_raw"].values, start=1):
            val = (m - i + 1) * p
            running_max = max(running_max, val)
            adj.append(min(1.0, running_max))
        g["p_adj"] = adj
        out.append(g)
    return pd.concat(out, ignore_index=True)

def wilcoxon_within_stratum(df, metric, stratum_cols, factor_col, a, b):
    """Pairwise Wilcoxon for two levels (a,b) of factor_col within a fixed stratum."""
    sub = df[df[factor_col].isin([a, b])]
    pivot = sub.pivot_table(index=stratum_cols + ["block_id"], columns=factor_col, values=metric, aggfunc="mean")
    pivot = pivot.dropna(subset=[a, b])
    if pivot.shape[0] < 5:  # need enough matched blocks
        return None
    x = pivot[a].values
    y = pivot[b].values
    stat, p = wilcoxon(x, y, zero_method="wilcox")
    row = {
        "metric": metric,
        "comparison": factor_col,
        "level1": a,
        "level2": b,
        "n_blocks": len(x),
        "p_raw": p,
        "cliffs_delta": cliffs_delta(x, y),
    }
    # record stratum values from first row (identical across)
    idx0 = pivot.index[0]
    if isinstance(idx0, tuple):
        for i, c in enumerate(stratum_cols):
            row[c] = idx0[i]
    else:
        row[stratum_cols[0]] = idx0
    return row

def friedman_summary(df, metric, stratum_cols, factor_col):
    """
    Friedman χ² test summary only (no CD figure).
    Returns dict or None.
    """
    pivot = df.pivot_table(index=stratum_cols + ["block_id"], columns=factor_col, values=metric, aggfunc="mean")
    pivot = pivot.dropna(axis=0, how="any")
    n_blocks, n_alts = pivot.shape
    if n_blocks < 5 or n_alts < 3:
        return None
    stat, p = friedmanchisquare(*[pivot[col] for col in pivot.columns])
    # simple ranks summary (mean rank, higher metric = better)
    mean_ranks = pivot.rank(axis=1, ascending=False).mean(axis=0).to_dict()
    out = {
        "metric": metric,
        "comparison": factor_col,
        "n_blocks": n_blocks,
        "k_alternatives": n_alts,
        "chi2": float(stat),
        "p_value": float(p),
        "alternatives": ";".join(pivot.columns.astype(str)),
        "mean_ranks": ";".join(f"{k}:{v:.3f}" for k, v in mean_ranks.items()),
    }
    # include stratum id
    idx0 = pivot.index[0]
    if isinstance(idx0, tuple):
        for i, c in enumerate(stratum_cols):
            out[c] = idx0[i]
    else:
        out[stratum_cols[0]] = idx0
    return out

def main():
    df = load_long()

    pair_rows = []
    friedman_rows = []

    # ---------- A) Compare MODELS within (resampling, feature_method) ----------
    for (resamp, feat), sub in df.groupby(["resampling", "feature_method"]):
        levels = sorted(sub["model"].unique())
        if len(levels) >= 2:
            for metric in METRICS:
                # pairwise Wilcoxon for all pairs
                for a, b in combinations(levels, 2):
                    row = wilcoxon_within_stratum(sub, metric, ["setting"], "model", a, b)
                    if row:
                        row.update({"resampling": resamp, "feature_method": feat})
                        pair_rows.append(row)
                # Friedman summary when ≥3 models
                if len(levels) >= 3:
                    fr = friedman_summary(sub[["setting","block_id","model",metric]], metric, ["setting"], "model")
                    if fr:
                        fr.update({"resampling": resamp, "feature_method": feat})
                        friedman_rows.append(fr)

    # ---------- B) Compare RESAMPLING within (model, feature_method) ----------
    for (model, feat), sub in df.groupby(["model", "feature_method"]):
        levels = sorted(sub["resampling"].unique())
        if len(levels) >= 2:
            for metric in METRICS:
                for a, b in combinations(levels, 2):
                    row = wilcoxon_within_stratum(sub, metric, ["setting"], "resampling", a, b)
                    if row:
                        row.update({"model": model, "feature_method": feat})
                        pair_rows.append(row)
                if len(levels) >= 3:
                    fr = friedman_summary(sub[["setting","block_id","resampling",metric]], metric, ["setting"], "resampling")
                    if fr:
                        fr.update({"model": model, "feature_method": feat})
                        friedman_rows.append(fr)

    # ---------- Outputs ----------
    if pair_rows:
        pairs = pd.DataFrame(pair_rows)
        pairs = holm_correction(pairs)
        pairs["significant_0.05"] = pairs["p_adj"] < 0.05
        pairs.to_csv(OUT_DIR / "table_4_1d.csv", index=False)
        print("✅ Saved Wilcoxon + Holm + Cliff’s Δ to outputs/table_4_1d.csv")
    else:
        print("⚠️ No matched strata for pairwise tests. Ensure configs differ by only one factor and share seeds/folds.")

    if friedman_rows:
        pd.DataFrame(friedman_rows).to_csv(OUT_DIR / "friedman_summary.csv", index=False)
        print("✅ Saved Friedman summary (no plots) to outputs/friedman_summary.csv")
    else:
        print("ℹ️ No strata had ≥3 alternatives; Friedman summary not written (this is OK).")

if __name__ == "__main__":
    main()
