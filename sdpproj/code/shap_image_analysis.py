# shap_image_analysis.py
import re, sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import matplotlib.pyplot as plt

# -------- Paths (exactly as in your screenshot) --------
ROOT = Path(__file__).resolve().parents[1]          # .../sdpproj
IMG_DIR = ROOT / "outputs" / "shap"                 # .../sdpproj/outputs/shap
OUT     = ROOT / "outputs" / "shap_analysis"        # results go here
OUT.mkdir(parents=True, exist_ok=True)

print("Searching:", IMG_DIR.resolve())
if not IMG_DIR.exists():
    print("❌ Folder does not exist:", IMG_DIR, file=sys.stderr)
    sys.exit(1)

# -------- Find images (PNG/JPG, non-recursive—since all are in this folder) --------
imgs = [p for p in IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
print(f"Found {len(imgs)} image(s).")
if not imgs:
    print("❌ No images found. Confirm files are in sdpproj/outputs/shap and are .png/.jpg", file=sys.stderr)
    sys.exit(1)

# -------- Parse dataset/run from file name: e.g. ant-1.4_rf_001_shap.png --------
name_re = re.compile(r"^(?P<ds>[A-Za-z0-9.\-]+)_rf_(?P<run>\d{3})_shap$", re.I)

def parse_name(stem: str):
    m = name_re.match(stem)
    if not m:
        return stem, None
    return m.group("ds"), int(m.group("run"))

# -------- OCR of feature labels from left side of the image --------
def ocr_features(path: Path):
    im = Image.open(path)
    w, h = im.size
    # Crop the left side where y-axis labels usually are.
    crop = im.crop((0, 0, int(w * 0.45), h))
    gray = ImageOps.grayscale(crop)
    text = pytesseract.image_to_string(gray, config="--psm 6")
    # Normalize tokens -> keep plausible feature names
    toks = [re.sub(r"[^A-Za-z0-9_]", "", t).lower() for t in text.splitlines()]
    feats = [t for t in toks if len(t) >= 2]
    # de-dup while preserving order
    seen, ordered = set(), []
    for f in feats:
        if f and f not in seen:
            seen.add(f)
            ordered.append(f)
    return ordered

# -------- Collect OCR rows --------
rows = []
for p in imgs:
    ds, run = parse_name(p.stem)
    feats = ocr_features(p)
    if not feats:
        rows.append({"dataset": ds, "run": run, "feature": None, "image": p.name, "note": "no_ocr_features"})
        continue
    for f in feats:
        rows.append({"dataset": ds, "run": run, "feature": f, "image": p.name, "note": ""})

df = pd.DataFrame(rows)
df.to_csv(OUT / "ocr_features_raw.csv", index=False)

valid = df.dropna(subset=["feature"])
if valid.empty:
    raise SystemExit("OCR extracted no labels. Ensure Tesseract is installed and labels are readable.")

# -------- Per-dataset frequency --------
freq = (valid.groupby(["dataset", "feature"])
              .size()
              .reset_index(name="appearances")
              .sort_values(["dataset", "appearances"], ascending=[True, False]))
freq.to_csv(OUT / "feature_frequencies.csv", index=False)

# -------- Global frequency --------
global_freq = (valid.groupby("feature")
                     .size()
                     .reset_index(name="total_appearances")
                     .sort_values("total_appearances", ascending=False))
global_freq.to_csv(OUT / "global_feature_frequency.csv", index=False)

# -------- Plot top features globally --------
plt.figure()
top = global_freq.head(15)
plt.barh(top["feature"][::-1], top["total_appearances"][::-1])
plt.xlabel("Appearances across RF runs & datasets")
plt.title("Top SHAP Features (Aggregate Frequency)")
plt.tight_layout()
plt.savefig(OUT / "global_feature_frequency.png", dpi=200)

print("✅ Done. Outputs in:", OUT)
