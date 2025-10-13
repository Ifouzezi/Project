from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[1]
DT = ROOT / "data_tidy"

def parse(p):
    m = re.match(r"tidy_(.+)_(.+)\.csv", p.name)
    return (m.group(1), m.group(2)) if m else (None, None)

def main():
    files = sorted(DT.glob("tidy_*_*.csv"))
    by_proj = {}
    for p in files:
        proj, ver = parse(p)
        if not proj: continue
        df = pd.read_csv(p)
        by_proj.setdefault(proj, []).append((ver, df))
    for proj, lst in by_proj.items():
        lst.sort(key=lambda x: x[0])   # sort by version string
        df_all = pd.concat([df for _, df in lst], ignore_index=True)
        out = DT / f"tidy_{proj}.csv"
        df_all.to_csv(out, index=False)
        print(f"✅ wrote {out} (rows={len(df_all)}, versions={len(lst)})")

if __name__ == "__main__":
    main()
