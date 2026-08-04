"""
04_aggregate.py — Combine all per-image CSVs into a master table grouped by condition.

Reads:   <mask-root>/<condition>/<stem>_objects.csv
         <mask-root>/<condition>/<stem>_ld_mito_contacts.csv
         <mask-root>/<condition>/<stem>_ld_ld_contacts.csv

Writes:  <mask-root>/all_objects.csv
         <mask-root>/all_ld_mito_contacts.csv
         <mask-root>/all_ld_ld_contacts.csv
         <mask-root>/per_image_summary.csv
         <mask-root>/per_condition_summary.csv
"""
import argparse, csv, re
from pathlib import Path
import pandas as pd

# Map any sub-folder name to a canonical condition. Add patterns as needed.
COND_PATTERNS = [
    (re.compile(r"^veh(icle|\b|\s)", re.I),  "Vehicle"),
    (re.compile(r"^veh\s*\d+",        re.I),  "Vehicle"),
    (re.compile(r"^1\s*h?\s*gip",     re.I),  "1h GIP"),
    (re.compile(r"^gip\s*1h",         re.I),  "1h GIP"),
    (re.compile(r"^on\s*gip",         re.I),  "ON GIP"),
    (re.compile(r"^gip\s*on",         re.I),  "ON GIP"),
    (re.compile(r"^gip\s*o\d",        re.I),  "ON GIP"),
]
def canonical_condition(parents):
    """Walk parent folder names (closest first) and return the first match."""
    for p in parents:
        for rx, cond in COND_PATTERNS:
            if rx.match(p.strip()):
                return cond
    return parents[0] if parents else "unknown"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-root", required=True)
    args = ap.parse_args()
    root = Path(args.mask_root)

    def collect(suffix):
        rows = []
        for f in sorted(root.rglob(f"*{suffix}")):
            try:
                df = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                continue
            if df.empty:
                continue
            df["image"] = f.stem.replace(suffix.replace(".csv", ""), "").rstrip("_")
            # Walk up from immediate parent toward root, collecting folder names
            # until we hit the mask root. Use canonical_condition to pick the
            # right one (handles nested subfolders like Veh/Veh 1/<image>.tif).
            parents = []
            cur = f.parent
            while cur != root and cur != cur.parent:
                parents.append(cur.name)
                cur = cur.parent
            df["condition"] = canonical_condition(parents)
            rows.append(df)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    objs = collect("_objects.csv")
    lm = collect("_ld_mito_contacts.csv")
    ll = collect("_ld_ld_contacts.csv")
    objs.to_csv(root / "all_objects.csv", index=False)
    lm.to_csv(root / "all_ld_mito_contacts.csv", index=False)
    ll.to_csv(root / "all_ld_ld_contacts.csv", index=False)
    print(f"all_objects: {len(objs)} rows")
    print(f"all_ld_mito_contacts: {len(lm)} rows")
    print(f"all_ld_ld_contacts: {len(ll)} rows")

    if not objs.empty:
        # per-image summary
        per_img = objs.groupby(["condition", "image", "type"]).agg(
            n=("id", "count"),
            mean_area_um2=("area_um2", "mean"),
            total_area_um2=("area_um2", "sum"),
            mean_length_um=("length_um", "mean"),
            mean_width_um=("width_um", "mean"),
        ).reset_index()
        per_img.to_csv(root / "per_image_summary.csv", index=False)
        print(f"per_image_summary: {len(per_img)} rows")

        # per-condition summary
        per_cond = objs.groupby(["condition", "type"]).agg(
            n_images=("image", "nunique"),
            n_total=("id", "count"),
            mean_area_um2=("area_um2", "mean"),
            mean_length_um=("length_um", "mean"),
            mean_width_um=("width_um", "mean"),
        ).reset_index()
        per_cond.to_csv(root / "per_condition_summary.csv", index=False)
        print(f"per_condition_summary:")
        print(per_cond.to_string(index=False))

if __name__ == "__main__":
    main()
