from pathlib import Path
import shutil
import re

# This file is expected at: sdpproj/code/collect_shap.py
# We resolve paths relative to that location.
SCRIPT_PATH = Path(__file__).resolve()
SDPPROJ_DIR = SCRIPT_PATH.parents[1]         # .../sdpproj
OUTPUTS_DIR = SDPPROJ_DIR / "outputs"        # .../sdpproj/outputs
DEST_DIR = OUTPUTS_DIR / "shap"              # .../sdpproj/outputs/shap

def safe_copy(src: Path, dest: Path) -> Path:
    """
    Copy src -> dest. If dest exists, append _1, _2, ... before the extension.
    Returns the final destination path used.
    """
    final = dest
    n = 1
    while final.exists():
        final = dest.with_name(f"{dest.stem}_{n}{dest.suffix}")
        n += 1
    shutil.copy2(src, final)
    return final

def extract_names(top_dir: Path, run_dir: Path) -> tuple[str, str, str]:
    """
    From a path like:
      sdpproj/outputs/ant-1.4_std/run_001_rf/shap.png
    produce:
      base   = 'ant-1.4'  (take part before the first underscore from top folder)
      number = '001'
      method = 'rf'
    """
    # Top-level name under outputs
    top_name = top_dir.name  # e.g., 'ant-1.4_std'
    base = top_name.split("_", 1)[0] if "_" in top_name else top_name

    run_name = run_dir.name   # e.g., 'run_001_rf'
    # number: first digits after 'run' and optional '_' or '-'
    m_num = re.search(r"^run[_-]?(\d+)", run_name, flags=re.IGNORECASE)
    number = m_num.group(1) if m_num else "000"

    # method: last underscore-separated token
    parts = run_name.split("_")
    method = parts[-1] if len(parts) >= 2 else "method"

    return base, number, method

def main():
    if not OUTPUTS_DIR.exists():
        raise SystemExit(f"Outputs folder not found: {OUTPUTS_DIR}")

    DEST_DIR.mkdir(parents=True, exist_ok=True)

    count = 0
    # Find all shap.png under outputs (any depth)
    for shap_path in OUTPUTS_DIR.rglob("shap.png"):
        # Skip anything already inside outputs/shap
        try:
            shap_path.relative_to(DEST_DIR)
            continue
        except ValueError:
            pass

        # Identify nearest 'run_*' ancestor and the top folder directly under outputs
        parents = list(shap_path.parents)
        run_dir = next((p for p in parents if p.name.lower().startswith("run_")), None)
        top_dir = next((p for p in parents if p.parent == OUTPUTS_DIR), None)

        if top_dir is None:
            # If structure is unexpected, put it with a generic name
            base, number, method = ("top", "000", "method")
        else:
            if run_dir is None:
                # No run_* folder; still use top for naming
                base = top_dir.name.split("_", 1)[0] if "_" in top_dir.name else top_dir.name
                number = "000"
                method = "method"
            else:
                base, number, method = extract_names(top_dir, run_dir)

        new_name = f"{base}_{method}_{number}_shap.png"
        dest_path = DEST_DIR / new_name
        final = safe_copy(shap_path, dest_path)
        print(f"Copied: {shap_path.relative_to(SDPPROJ_DIR)} -> {final.relative_to(SDPPROJ_DIR)}")
        count += 1

    if count == 0:
        print("No shap.png files found under outputs/.")
    else:
        print(f"Done. {count} file(s) collected in {DEST_DIR}.")

if __name__ == "__main__":
    main()
