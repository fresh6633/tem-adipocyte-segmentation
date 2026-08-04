"""Produce an xlsx for HMAD R2 (QC'd hmadmodel) in the same layout as the R1 workbook.

R2 specifics:
  - Manual data exists for VEHICLE ONLY; 1h GIP & ON GIP manual columns
    are empty in every R2 txt file -> those auto columns have no manual comparison.
  - No Raw_Dataset workbooks (no hand-traced cell areas). Mito-per-area AUTO uses the
    full image area for all images; MANUAL reference comes from the per-area txt (Veh).
"""
import pandas as pd, numpy as np, re
from pathlib import Path
from paths import MASK_ROOT, HMAD_ROOT

R2  = MASK_ROOT / "HMAD_Repeat_2_hmadmodel"
MAN = HMAD_ROOT / "Repeat 2"
OUT_XLSX = MAN / "HMAD_Repeat_2_auto_summary.xlsx"

COND = ["Vehicle", "1h GIP", "ON GIP"]
MAP  = {"Veh": "Vehicle", "GIP 1h": "1h GIP", "GIP ON": "ON GIP"}

objs = pd.read_csv(R2/"all_objects.csv");          objs["condition"] = objs["condition"].replace(MAP)
lm   = pd.read_csv(R2/"all_ld_mito_contacts.csv"); lm["condition"]   = lm["condition"].replace(MAP)
summ = pd.read_csv(R2/"per_image_summary.csv");    summ["condition"] = summ["condition"].replace(MAP)

# --- per-image pixel size (correct scale) from XResolution; rescale from pixel counts ---
from scale_util import build_scale_map, rescale_objs_lm, frame_um2_map
_scale = build_scale_map(str(MAN))   # Repeat 2 folder holds the original images
_med = rescale_objs_lm(objs, lm, _scale)
FRAME_BY_IMG = frame_um2_map(summ["image"].unique(), _scale, _med)
print(f"R2 pixel size: per-image XResolution, median {_med:.2f} nm/px "
      f"({sum(1 for i in summ['image'].unique() if i not in _scale)} images used fallback)")

def cols_to_df(by_cond):
    max_n = max([len(by_cond.get(c, [])) for c in COND] + [0])
    return pd.DataFrame({c: list(by_cond.get(c, [])) + [None]*(max_n - len(by_cond.get(c, []))) for c in COND})

def per_image_mito_count(min_area=0.0):
    out = {c: [] for c in COND}
    for c in COND:
        for img in sorted(summ[summ["condition"]==c]["image"].unique()):
            n = objs[(objs["condition"]==c) & (objs["image"]==img) &
                     (objs["type"]=="mito") & (objs["area_um2"]>=min_area)].shape[0]
            out[c].append(n)
    return cols_to_df(out)

mito_num      = per_image_mito_count(0.0)
mito_num_filt = per_image_mito_count(0.04)

def all_areas(label, min_area=0.0):
    out = {c: objs[(objs["condition"]==c) & (objs["type"]==label) & (objs["area_um2"]>=min_area)]["area_um2"].sort_values(ascending=False).tolist() for c in COND}
    return cols_to_df(out)

mito_area_all      = all_areas("mito", 0.0)
mito_area_all_filt = all_areas("mito", 0.04)
ld_area_all        = all_areas("LD", 0.0)

def all_dims(label, col):
    return cols_to_df({c: objs[(objs["condition"]==c) & (objs["type"]==label)][col].sort_values(ascending=False).tolist() for c in COND})

mito_length = all_dims("mito", "length_um"); mito_width = all_dims("mito", "width_um")
ld_length   = all_dims("LD",   "length_um"); ld_width   = all_dims("LD",   "width_um")
contact_len = cols_to_df({c: lm[lm["condition"]==c]["contact_length_um"].sort_values(ascending=False).tolist() for c in COND})
pct_perim   = cols_to_df({c: lm[lm["condition"]==c]["pct_mito_perim"].sort_values(ascending=False).tolist() for c in COND})

def per_image_pct_contact(min_area=0.04):
    out = {c: [] for c in COND}
    for c in COND:
        for img in sorted(summ[summ["condition"]==c]["image"].unique()):
            n_mito = objs[(objs["condition"]==c) & (objs["image"]==img) & (objs["type"]=="mito") & (objs["area_um2"]>=min_area)].shape[0]
            n_ct = lm[(lm["condition"]==c) & (lm["image"]==img)]["mito_id"].nunique()
            out[c].append(round(n_ct/n_mito*100, 3) if n_mito else 0)
    return cols_to_df(out)
pct_contact_filt = per_image_pct_contact(0.04)

def avg_row(df): return {c: round(df[c].dropna().astype(float).mean(), 4) if df[c].notna().any() else None for c in COND}

# auto mito-per-(full)-image-area
def auto_mpa_per_image():
    out = {c: [] for c in COND}
    for c in COND:
        for img in sorted(summ[summ["condition"]==c]["image"].unique()):
            n = objs[(objs["condition"]==c)&(objs["image"]==img)&(objs["type"]=="mito")&(objs["area_um2"]>=0.04)].shape[0]
            out[c].append(round(n/FRAME_BY_IMG[img], 4))
    return out
mpa_auto = auto_mpa_per_image()
mpa_cols = cols_to_df(mpa_auto)

avg_table = pd.DataFrame([
    {"metric": "Mito count per image (no filter)",        **avg_row(mito_num)},
    {"metric": "Mito count per image (>=0.04 µm²)",       **avg_row(mito_num_filt)},
    {"metric": "Mito mean area µm² (>=0.04 µm²)",         **avg_row(mito_area_all_filt)},
    {"metric": "Mito median area µm² (>=0.04 µm²)",       **{c: round(pd.to_numeric(mito_area_all_filt[c]).median(), 4) if mito_area_all_filt[c].notna().any() else None for c in COND}},
    {"metric": "Mito mean length µm",                      **avg_row(mito_length)},
    {"metric": "Mito mean width µm",                       **avg_row(mito_width)},
    {"metric": "LD count per image",                       **{c: round(objs[(objs["condition"]==c)&(objs["type"]=="LD")].groupby("image").size().mean(), 2) for c in COND}},
    {"metric": "LD mean area µm²",                         **avg_row(ld_area_all)},
    {"metric": "LD median area µm²",                       **{c: round(pd.to_numeric(ld_area_all[c]).median(), 4) if ld_area_all[c].notna().any() else None for c in COND}},
    {"metric": "LD mean length µm",                        **avg_row(ld_length)},
    {"metric": "LD mean width µm",                         **avg_row(ld_width)},
    {"metric": "Mean LD-mito contact length µm",           **avg_row(contact_len)},
    {"metric": "Mean % of mito perimeter in contact",      **avg_row(pct_perim)},
    {"metric": "Mean % of mitos with LD contact (>=0.04)", **avg_row(pct_contact_filt)},
    {"metric": "Mito per image area (auto, full frame)",   **{c: round(np.mean(mpa_auto[c]), 4) for c in COND}},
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
        "auto_mito_per_image_area": round(n_mito_filt/FRAME_BY_IMG[img], 4),
        "mean_mito_area_um2_filt": round(mean_mito_area_filt, 3) if pd.notna(mean_mito_area_filt) else None,
        "mean_ld_area_um2": round(mean_ld_area, 3) if pd.notna(mean_ld_area) else None,
        "mean_contact_length_um": round(mean_contact, 3) if pd.notna(mean_contact) else None,
    })
per_img_df = pd.DataFrame(per_img)

# ---- Manual vs auto (Vehicle only for R2) ----
def manual(fn):
    df = pd.read_csv(MAN/fn, sep="\t"); df.columns = [x.replace('"','').strip() for x in df.columns]
    return {c: pd.to_numeric(df[c], errors="coerce").dropna().values for c in COND}
def _stat(a, stat):
    if len(a) == 0: return np.nan
    return float(np.mean(a) if stat=="mean" else np.median(a))
m_mito = manual("Mito area.txt"); m_ld = manual("ALL LD Size.txt")
m_clen = manual("LD-MC Length.txt"); m_pct = manual("% of MC that forms LD-MC .txt")
m_mpa  = manual("Mito Number per Area of cell.txt")
a_mito = {c: objs[(objs.condition==c)&(objs.type=="mito")&(objs.area_um2>=0.04)]["area_um2"].values for c in COND}
a_ld   = {c: objs[(objs.condition==c)&(objs.type=="LD")]["area_um2"].values for c in COND}
a_clen = {c: lm[lm.condition==c]["contact_length_um"].values for c in COND}
a_pct  = {c: lm[lm.condition==c]["pct_mito_perim"].values for c in COND}
a_mpa  = {c: np.array(mpa_auto[c]) for c in COND}
def cmp_rows(name, M, A, stat):
    return {"metric": f"{name} ({stat})",
            **{f"{c} (manual)": round(_stat(M[c],stat),3) for c in COND},
            **{f"{c} (auto)":   round(_stat(A[c],stat),3) for c in COND}}
compare = pd.DataFrame([
    cmp_rows("Mito area µm²", m_mito, a_mito, "median"),
    cmp_rows("Mito area µm²", m_mito, a_mito, "mean"),
    cmp_rows("LD area µm²",   m_ld,   a_ld,   "median"),
    cmp_rows("LD area µm²",   m_ld,   a_ld,   "mean"),
    cmp_rows("LD-mito contact µm", m_clen, a_clen, "median"),
    cmp_rows("LD-mito contact µm", m_clen, a_clen, "mean"),
    cmp_rows("% mito perim in contact", m_pct, a_pct, "mean"),
    cmp_rows("Mito per cell area", m_mpa, a_mpa, "mean"),
])
compare = compare[["metric"] + [f"{c} (manual)" for c in COND] + [f"{c} (auto)" for c in COND]]

notes = pd.DataFrame({"Notes": [
    "HMAD Repeat 2 — automated segmentation, post-QC (hmadmodel / Cellpose fine-tuned on HMAD).",
    "Pipeline: MitoNet v1 mini + Cellpose 4 (HMAD-trained) + manual QC in napari + custom contact analysis.",
    "Dataset: 33 images (Vehicle 10 / 1h GIP 12 / ON GIP 11).",
    "MANUAL data exists for VEHICLE ONLY in R2 — 1h GIP & ON GIP manual columns are",
    "  empty in the source txt files, so Manual_vs_Auto shows NaN for those (auto values are still valid).",
    "Mito 'filtered' = area >= 0.04 µm². Contact tolerance: LD<->mito within 70 nm (~6 px). Pixel 11.1 nm/px.",
    "% mito perimeter in contact: measured from the MITO side (mito boundary length in contact /",
    "  mito perimeter), capped at 100% (fixed in 03_measure.py).",
    "Mito Number per Area of cell (Mito_Number_Per_Area sheet): AUTO density = filtered mito count /",
    "  FULL IMAGE AREA (516.78 µm²) for all 33 images. R2 has no Raw_Dataset (no hand-traced areas);",
    "  manual per-area reference (Vehicle only) is the source 'Mito Number per Area of cell.txt'.",
    "CAVEAT: where cells have small LDs (1h GIP) the HMAD model misses/merges them, under-counting LD",
    "  number and over-estimating LD area; ON GIP large unilocular LDs segment well (same as R1).",
]})

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    notes.to_excel(w, sheet_name="README", index=False)
    avg_table.to_excel(w, sheet_name="Summary_averages", index=False)
    compare.to_excel(w, sheet_name="Manual_vs_Auto", index=False)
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
print("Summary averages:"); print(avg_table.to_string(index=False))
print("\nManual vs Auto (Vehicle only has manual):"); print(compare.to_string(index=False))
