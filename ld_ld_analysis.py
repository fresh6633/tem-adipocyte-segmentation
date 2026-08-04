"""
ld_ld_analysis.py — LD-LD contact ("fusion") analysis across the QC'd HMAD + iBA
mask sets, with a small bridging tolerance so touching/fused droplets are counted.

Two LDs are "in contact" if a boundary pixel of one lies within `tol` of the other
(Cellpose splits truly-fused droplets with a ~1-2 px gap, so a little tolerance is
needed). Per-image pixel size is read from each TIFF's XResolution (clamped), and
tol_px is computed per image, so the physical tolerance is consistent everywhere.

Outputs one workbook with a Summary sheet (dataset x condition) plus per-dataset
per-image sheets.
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd, tifffile
from skimage.measure import regionprops
from skimage.morphology import binary_dilation, binary_erosion, disk
from scale_util import build_scale_map
from paths import DATA_ROOT

HOME = Path.home()
ICL = DATA_ROOT
# (label, QC'd mask root, original-image root for per-image scale)
DATASETS = [
    ("HMAD R1", HOME/"tem_masks/HMAD_Repeat_1_hmadmodel", ICL/"HMADs EM/HMAD EM/Repeat 1"),
    ("HMAD R2", HOME/"tem_masks/HMAD_Repeat_2_hmadmodel", ICL/"HMADs EM/HMAD EM/Repeat 2"),
    ("HMAD R3", HOME/"tem_masks/HMAD_Repeat_3",            ICL/"HMADs EM/HMAD EM/Repeat 3"),
    ("iBA R1",  HOME/"tem_masks/iBA_Repeat_1_stockcpsam",  ICL/"EM iBA 25.02.26/Repeat 1"),
    ("iBA R2",  HOME/"tem_masks/iBA_Repeat_2_stockcpsam",  ICL/"EM iBA 25.02.26/Repeat 2"),
    ("iBA R3",  HOME/"tem_masks/iBA_Repeat_3_stockcpsam",  ICL/"EM iBA 25.02.26/Repeat 3"),
    ("HMAD new R1", HOME/"tem_masks/HMAD_new_rep1", ICL/"HMADs EM/HMAD EM/new hmad EM"),
    ("HMAD new R2", HOME/"tem_masks/HMAD_new_rep2", ICL/"HMADs EM/HMAD EM/new hmad EM"),
    ("HMAD new R3", HOME/"tem_masks/HMAD_new_rep3", ICL/"HMADs EM/HMAD EM/new hmad EM"),
    ("iBA new3", HOME/"tem_masks/iBA_new3_stockcpsam", ICL/"EM iBA 25.02.26/new iBA3"),
]
COND_PATTERNS = [
    (re.compile(r"^veh", re.I), "Vehicle"),
    (re.compile(r"^1\s*h?\s*gip", re.I), "1h GIP"),
    (re.compile(r"^gip\s*1h", re.I), "1h GIP"),
    (re.compile(r"^on\s*gip", re.I), "ON GIP"),
    (re.compile(r"^gip\s*on", re.I), "ON GIP"),
    (re.compile(r"^gip\s*o", re.I), "ON GIP"),
]
COND = ["Vehicle", "1h GIP", "ON GIP"]
EXCLUDE = ("_setaside", "_strays", "_spurious")

def cond_of(parts):
    for p in parts:
        for rx, c in COND_PATTERNS:
            if rx.match(p.strip()):
                return c
    return None

def ld_ld_for_image(ld, tol_px):
    """Return list of (i, j, contact_len_px) for LD pairs within tol_px."""
    labels = [int(r.label) for r in regionprops(ld)]
    if len(labels) < 2:
        return [], len(labels)
    B = {i: (ld == i) for i in labels}
    bnd = {i: (B[i] & ~binary_erosion(B[i])) for i in labels}      # boundary pixels
    dil = {i: binary_dilation(B[i], disk(tol_px)) for i in labels} if tol_px > 0 else B
    rows = []
    for a in range(len(labels)):
        i = labels[a]
        for b in range(a+1, len(labels)):
            j = labels[b]
            # boundary of i within tol of j (and vice versa) -> take the larger side
            ci = int((bnd[i] & dil[j]).sum())
            cj = int((bnd[j] & dil[i]).sum())
            c = max(ci, cj)
            if c > 0:
                rows.append((i, j, c))
    return rows, len(labels)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol-nm", type=float, default=20.0, help="LD-LD bridging tolerance (nm)")
    ap.add_argument("--pixel-nm", type=float, default=7.86, help="fallback nm/px")
    ap.add_argument("--out", default=str(ICL/"LD-LD_contacts_summary.xlsx"))
    args = ap.parse_args()

    summary_rows = []
    per_image_by_ds = {}
    for label, mask_root, img_root in DATASETS:
        if not mask_root.exists():
            print(f"{label}: mask root missing, skip"); continue
        scale = build_scale_map(str(img_root)) if img_root.exists() else {}
        med = float(np.median(list(scale.values()))) if scale else args.pixel_nm
        per_img = []
        for ldp in sorted(mask_root.rglob("*_ld.tif")):
            if any(x in ldp.parts for x in EXCLUDE):
                continue
            stem = ldp.name[:-len("_ld.tif")]
            parents = [p.name for p in ldp.parents]
            c = cond_of(parents) or "unknown"
            nm = scale.get(stem, med)
            sc = nm / 1000.0
            tol_px = int(round(args.tol_nm / nm))
            ld = tifffile.imread(ldp)
            pairs, n_ld = ld_ld_for_image(ld, tol_px)
            fused_lds = set()
            for i, j, _ in pairs:
                fused_lds.add(i); fused_lds.add(j)
            mean_len = np.mean([c_*sc for *_, c_ in pairs]) if pairs else 0.0
            per_img.append({"dataset": label, "condition": c, "image": stem,
                            "n_LD": n_ld, "n_LDLD_contacts": len(pairs),
                            "n_LD_fused": len(fused_lds),
                            "pct_LD_fused": round(len(fused_lds)/n_ld*100, 1) if n_ld else 0,
                            "mean_contact_len_um": round(mean_len, 4)})
        df = pd.DataFrame(per_img)
        per_image_by_ds[label] = df
        for c in COND:
            sub = df[df.condition == c]
            if sub.empty:
                continue
            tot_ld = int(sub.n_LD.sum()); tot_pairs = int(sub.n_LDLD_contacts.sum())
            tot_fused = int(sub.n_LD_fused.sum())
            lens = [v for v in sub.mean_contact_len_um if v > 0]
            summary_rows.append({"dataset": label, "condition": c,
                                 "n_images": len(sub), "total_LD": tot_ld,
                                 "n_LDLD_contacts": tot_pairs,
                                 "LDLD_contacts_per_image": round(tot_pairs/len(sub), 2),
                                 "n_LD_fused": tot_fused,
                                 "pct_LD_fused": round(tot_fused/tot_ld*100, 1) if tot_ld else 0,
                                 "mean_contact_len_um": round(np.mean(lens), 4) if lens else 0})
        print(f"{label}: {len(df)} images, scale median {med:.2f} nm/px, "
              f"{int(df.n_LDLD_contacts.sum())} LD-LD contacts")

    summ = pd.DataFrame(summary_rows)
    with pd.ExcelWriter(args.out, engine="openpyxl") as w:
        notes = pd.DataFrame({"Notes": [
            f"LD-LD contact (fusion) analysis. Tolerance = {args.tol_nm} nm (per-image tol_px).",
            "Two LDs are 'in contact/fused' if a boundary pixel of one is within the tolerance of",
            "  the other (bridges the 1-2 px gap Cellpose leaves between truly-touching droplets).",
            "Per-image pixel size from XResolution (clamped); tol_px computed per image.",
            "Masks: the same QC'd LD masks used for the other metrics (HMAD hmadmodel, iBA stockcpsam).",
            "n_LD_fused = LDs involved in >=1 contact; pct_LD_fused = n_LD_fused / total LD.",
            "mean_contact_len_um = mean shared-boundary length of contacting pairs.",
        ]})
        notes.to_excel(w, sheet_name="README", index=False)
        summ.to_excel(w, sheet_name="Summary", index=False)
        for label, df in per_image_by_ds.items():
            df.to_excel(w, sheet_name=label.replace(" ", "_")[:31], index=False)
    print(f"\nwrote {args.out}")
    print(summ.to_string(index=False))

if __name__ == "__main__":
    main()
