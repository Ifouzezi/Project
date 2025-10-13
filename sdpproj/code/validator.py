import pandas as pd, numpy as np
df = pd.read_csv("data_raw/ivy-2.0_std.csv")

assert "label" in df.columns
assert set(df["label"].unique()) <= {0,1}
non_label = [c for c in df.columns if c != "label"]
assert all(np.issubdtype(df[c].dtype, np.number) for c in non_label)

df = df.drop(columns=[c for c in non_label if df[c].nunique() <= 1])  # drop constants
assert df["label"].nunique() == 2
assert not df.isna().any().any()

print("✅ looks standardized:", df.shape)
