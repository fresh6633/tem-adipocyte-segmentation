"""Produce an xlsx for HMAD R3 (post-QC) in the same column layout as R1/R2 txt files."""
import pandas as pd, numpy as np
from pathlib import Path
from paths import MASK_ROOT, HMAD_ROOT

R3 = MASK_ROOT / "HMAD_Repeat_3"
OUT = HMAD_ROOT / "Repeat 3"
OUT.mkdir(parents=True, exist_ok=True)
OUT_XLSX = OUT / "HMAD_Repeat_3_summary.xlsx"

COND = ["Vehicle", "1h GIP", "ON GIP"]
MAP = {"Veh":"Vehicle","GIP 1h":"1h GIP","GIP ON":"ON GIP"}

objs = pd.read_csv(R3/"all_objects.csv"); objs["condition"] = objs["condition"].replace(MAP)
lm   = pd.read_csv(R3/"all_ld_mito_contacts.csv"); lm["condition"] = lm["condition"].replace(MAP)
summ = pd.read_csv(R3/"per_image_summary.csv"); summ["condition"] = summ["condition"].replace(MAP)

# --- per-image pixel size (correct scale) from XResolution; rescale from pixel counts ---
from scale_util import build_scale_map, rescale_objs_lm, frame_um2_map
_scale = build_scale_map(str(OUT))   # Repeat 3 folder holds the original images
_med = rescale_objs_lm(objs, lm, _scale)
FRAME_BY_IMG = frame_um2_map(summ["image"].unique(), _scale, _med)
print(f"R3 pixel size: per-image XResolution, median {_med:.2f} nm/px "
      f"({sum(1 for i in summ['image'].unique() if i not in _scale)} images used fallback)")

def cols_to_df(by_cond):
    max_n = max(len(by_cond.get(c, [])) for c in COND)
    return pd.DataFrame({c: list(by_cond.get(c, [])) + [None]*(max_n - len(by_cond.get(c, []))) for c in COND})

def per_image_mito_count(min_area=0.0):
    out = {c: [] for c in COND}
    for c in COND:
        for img in sorted(summ[summ["condition"]==c]["image"].unique()):
            n = objs[(objs["condition"]==c) & (objs["image"]==img) &
                     (objs["type"]=="mito") & (objs["area_um2"]>=min_area)].shape[0]
            out[c].append(n)
    return cols_to_df(out)

mito_num       = per_image_mito_count(0.0)
mito_num_filt  = per_image_mito_count(0.04)

def all_areas(label, min_area=0.0):
    out = {c: [] for c in COND}
    for c in COND:
        out[c] = objs[(objs["condition"]==c) & (objs["type"]==label) & (objs["area_um2"]>=min_area)]["area_um2"].sort_values(ascending=False).tolist()
    return cols_to_df(out)

mito_area_all      = all_areas("mito", 0.0)
mito_area_all_filt = all_areas("mito", 0.04)
ld_area_all        = all_areas("LD", 0.0)

def all_dims(label, col):
    out = {c: objs[(objs["condition"]==c) & (objs["type"]==label)][col].sort_values(ascending=False).tolist() for c in COND}
    return cols_to_df(out)

mito_length = all_dims("mito", "length_um")
mito_width  = all_dims("mito", "width_um")
ld_length   = all_dims("LD",   "length_um")
ld_width    = all_dims("LD",   "width_um")

contact_len = cols_to_df({c: lm[lm["condition"]==c]["contact_length_um"].sort_values(ascending=False).tolist() for c in COND})

def per_image_pct_contact(min_area=0.04):
    out = {c: [] for c in COND}
    for c in COND:
        for img in sorted(summ[summ["condition"]==c]["image"].unique()):
            n_mito = objs[(objs["condition"]==c) & (objs["image"]==img) & (objs["type"]=="mito") & (objs["area_um2"]>=min_area)].shape[0]
            n_ct = lm[(lm["condition"]==c) & (lm["image"]==img)]["mito_id"].nunique()
            out[c].append(round(n_ct/n_mito*100, 3) if n_mito else 0)
    return cols_to_df(out)

pct_contact_filt = per_image_pct_contact(0.04)

# % of mito perimeter in contact (per-contact distribution), 3-column
pct_perim = cols_to_df({c: lm[lm["condition"]==c]["pct_mito_perim"].sort_values(ascending=False).tolist() for c in COND})

# Mito number per area of cell — AUTO = filtered mito count / full image area (per-image scale)
def mito_per_area():
    out = {c: [] for c in COND}
    for c in COND:
        for img in sorted(summ[summ["condition"]==c]["image"].unique()):
            n = objs[(objs["condition"]==c) & (objs["image"]==img) & (objs["type"]=="mito") & (objs["area_um2"]>=0.04)].shape[0]
            out[c].append(round(n / FRAME_BY_IMG[img], 4))
    return cols_to_df(out)
mpa_cols = mito_per_area()

def avg_row(df): return {c: round(df[c].dropna().astype(float).mean(), 4) for c in COND}

avg_table = pd.DataFrame([
    {"metric": "Mito count per image (no filter)",        **avg_row(mito_num)},
    {"metric": "Mito count per image (>=0.04 µm²)",       **avg_row(mito_num_filt)},
    {"metric": "Mito mean area µm² (>=0.04 µm²)",         **avg_row(mito_area_all_filt)},
    {"metric": "Mito mean length µm",                      **avg_row(mito_length)},
    {"metric": "Mito mean width µm",                       **avg_row(mito_width)},
    {"metric": "LD count per image",                       **{c: round(objs[(objs["condition"]==c)&(objs["type"]=="LD")].groupby("image").size().mean(), 2) for c in COND}},
    {"metric": "LD mean area µm²",                         **avg_row(ld_area_all)},
    {"metric": "LD mean length µm",                        **avg_row(ld_length)},
    {"metric": "LD mean width µm",                         **avg_row(ld_width)},
    {"metric": "Mean LD-mito contact length µm",           **avg_row(contact_len)},
    {"metric": "Mean % of mitos with LD contact (>=0.04)", **avg_row(pct_contact_filt)},
])

per_img = []
for img in sorted(summ["image"].unique()):
    c = summ[summ["image"]==img]["condition"].iloc[0]
    n_mito_raw  = objs[(objs["image"]==img) & (objs["type"]=="mito")].shape[0]
    n_mito_filt = objs[(objs["image"]==img) & (objs["type"]=="mito") & (objs["area_um2"]>=0.04)].shape[0]
    n_ld        = objs[(objs["image"]==img) & (objs["type"]=="LD")].shape[0]
    n_contact_pairs = lm[lm["image"]==img].shape[0]
    n_mito_ct = lm[lm["image"]==img]["mito_id"].nunique()
    mean_mito_area_filt = objs[(objs["image"]==img) & (objs["type"]=="mito") & (objs["area_um2"]>=0.04)]["area_um2"].mean()
    mean_ld_area = objs[(objs["image"]==img) & (objs["type"]=="LD")]["area_um2"].mean()
    mean_contact = lm[lm["image"]==img]["contact_length_um"].mean()
    per_img.append({
        "image": img, "condition": c,
        "n_mito_raw": n_mito_raw, "n_mito_filt": n_mito_filt, "n_ld": n_ld,
        "n_ld_mito_contacts": n_contact_pairs, "n_mitos_in_contact": n_mito_ct,
        "pct_mitos_in_contact": round(n_mito_ct/n_mito_filt*100,2) if n_mito_filt else 0,
        "mean_mito_area_um2_filt": round(mean_mito_area_filt, 3) if pd.notna(mean_mito_area_filt) else None,
        "mean_ld_area_um2": round(mean_ld_area, 3) if pd.notna(mean_ld_area) else None,
        "mean_contact_length_um": round(mean_contact, 3) if pd.notna(mean_contact) else None,
    })
per_img_df = pd.DataFrame(per_img)

notes = pd.DataFrame({"Notes": [
    "HMAD Repeat 3 — post-QC + bugfix automated segmentation output",
    "Pipeline: MitoNet v1 mini + Cellpose 4 + manual QC in napari + custom contact analysis",
    "Dataset: 31 images (Vehicle 10 / 1h GIP 10 / ON GIP 11). veh3 2 removed.",
    "Bug fix (May 28): LD-mito overlap is now resolved BEFORE dilation, preventing huge",
    "  spurious contact lengths when a mito sat entirely inside an LD's QC-drawn boundary.",
    "Mito 'filtered' = area >= 0.04 µm² (matches smallest manual mito in R1/R2)",
    "Contact tolerance: LD↔mito within 70 nm (≈6 px) counts as contact",
    "Pixel size: 11.1 nm/px",
]})

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    notes.to_excel(w, sheet_name="README", index=False)
    avg_table.to_excel(w, sheet_name="Summary_averages", index=False)
    per_img_df.to_excel(w, sheet_name="Per_image_summary", index=False)
    mpa_cols.to_excel(w, sheet_name="Mito_Number_Per_Area", index=False)
    mito_num.to_excel(w, sheet_name="Mito_Number", index=False)
    mito_num_filt.to_excel(w, sheet_name="Mito_Number_filtered", index=False)
    mito_area_all.to_excel(w, sheet_name="Mito_Area", index=False)
    mito_area_all_filt.to_excel(w, sheet_name="Mito_Area_filtered", index=False)
    mito_length.to_excel(w, sheet_name="Mito_Length", index=False)
    mito_width.to_excel(w, sheet_name="Mito_Width", index=False)
    ld_area_all.to_excel(w, sheet_name="LD_Area", index=False)
    ld_length.to_excel(w, sheet_name="LD_Length", index=False)
    ld_width.to_excel(w, sheet_name="LD_Width", index=False)
    contact_len.to_excel(w, sheet_name="LD_Mito_Contact_Length", index=False)
    pct_perim.to_excel(w, sheet_name="Pct_Mito_Perim_In_Contact", index=False)
    pct_contact_filt.to_excel(w, sheet_name="Pct_Mitos_With_LD_Contact", index=False)

print(f"wrote {OUT_XLSX}\n")
print("Summary averages (post-fix):")
print(avg_table.to_string(index=False))
