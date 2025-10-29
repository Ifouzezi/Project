from pathlib import Path
import pandas as pd

SRC = Path("data_raw_in")      # folder containing jdt.csv, lucene.csv
DST = Path("data_raw_clean")   # new folder for fixed CSVs
DST.mkdir(exist_ok=True)

for f in SRC.glob("*.csv"):
    try:
        # read with semicolon separator
        df = pd.read_csv(f, sep=";", engine="python")
        # write as real comma-separated CSV
        out = DST / f.name
        df.to_csv(out, index=False)
        print(f"✅ Converted {f.name} -> {out.name} ({len(df)} rows)")
    except Exception as e:
        print(f"⚠️  {f.name}: {e}")

print("\nAll semicolon files converted to standard CSV format.")
