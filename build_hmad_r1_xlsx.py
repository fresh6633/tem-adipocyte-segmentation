"""Produce an xlsx for HMAD R1 (QC'd hmadmodel) in the same column layout as R3/R1/R2 files."""
import pandas as pd, numpy as np, re
from pathlib import Path
from paths import MASK_ROOT, HMAD_ROOT

R1  = MASK_ROOT / "HMAD_Repeat_1_hmadmodel"
MAN = HMAD_ROOT / "Repeat 1"
OUT_XLSX = MAN / "HMAD_Repeat_1_auto_summary.xlsx"

COND = ["Vehicle", "1h GIP", "ON GIP"]
MAP  = {"Veh": "Vehicle", "GIP 1h": "1h GIP", "GIP ON": "ON GIP"}  # identity-safe

objs = pd.read_csv(R1/"all_objects.csv");            objs["condition"] = objs["condition"].replace(MAP)
lm   = pd.read_csv(R1/"all_ld_mito_contacts.csv");   lm["condition"]   = lm["condition"].replace(MAP)
summ = pd.read_csv(R1/"per_image_summary.csv");      summ["condition"] = summ["condition"].replace(MAP)

# --- per-image pixel size (correct scale) from XResolution; rescale from pixel counts ---
from scale_util import build_scale_map, rescale_objs_lm, frame_um2_map
_scale = build_scale_map(str(MAN))   # Repeat 1 folder holds the original images
_med = rescale_objs_lm(objs, lm, _scale)
FRAME_BY_IMG = frame_um2_map(summ["image"].unique(), _scale, _med)
print(f"R1 pixel size: per-image XResolution, median {_med:.2f} nm/px "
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

def avg_row(df): return {c: round(df[c].dropna().astype(float).mean(), 4) for c in COND}

avg_table = pd.DataFrame([
    {"metric": "Mito count per image (no filter)",        **avg_row(mito_num)},
    {"metric": "Mito count per image (>=0.04 µm²)",       **avg_row(mito_num_filt)},
    {"metric": "Mito mean area µm² (>=0.04 µm²)",         **avg_row(mito_area_all_filt)},
    {"metric": "Mito median area µm² (>=0.04 µm²)",       **{c: round(pd.to_numeric(mito_area_all_filt[c]).median(), 4) for c in COND}},
    {"metric": "Mito mean length µm",                      **avg_row(mito_length)},
    {"metric": "Mito mean width µm",                       **avg_row(mito_width)},
    {"metric": "LD count per image",                       **{c: round(objs[(objs["condition"]==c)&(objs["type"]=="LD")].groupby("image").size().mean(), 2) for c in COND}},
    {"metric": "LD mean area µm²",                         **avg_row(ld_area_all)},
    {"metric": "LD median area µm²",                       **{c: round(pd.to_numeric(ld_area_all[c]).median(), 4) for c in COND}},
    {"metric": "LD mean length µm",                        **avg_row(ld_length)},
    {"metric": "LD mean width µm",                         **avg_row(ld_width)},
    {"metric": "Mean LD-mito contact length µm",           **avg_row(contact_len)},
    {"metric": "Mean % of mito perimeter in contact",      **avg_row(pct_perim)},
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

# ---- Manual vs auto comparison (distribution medians/means of pooled objects) ----
def manual(fn):
    df = pd.read_csv(MAN/fn, sep="\t"); df.columns = [x.replace('"','').strip() for x in df.columns]
    return {c: pd.to_numeric(df[c], errors="coerce").dropna().values for c in COND}
m_mito = manual("Mito area.txt"); m_ld = manual("ALL LD Size.txt")
m_clen = manual("LD-MC Length.txt"); m_pct = manual("% of MC that forms LD-MC .txt")
a_mito = {c: objs[(objs.condition==c)&(objs.type=="mito")&(objs.area_um2>=0.04)]["area_um2"].values for c in COND}
a_ld   = {c: objs[(objs.condition==c)&(objs.type=="LD")]["area_um2"].values for c in COND}
a_clen = {c: lm[lm.condition==c]["contact_length_um"].values for c in COND}
a_pct  = {c: lm[lm.condition==c]["pct_mito_perim"].values for c in COND}
def cmp_rows(name, M, A, stat):
    f = np.mean if stat=="mean" else np.median
    return {"metric": f"{name} ({stat})",
            **{f"{c} (manual)": round(float(f(M[c])),3) for c in COND},
            **{f"{c} (auto)":   round(float(f(A[c])),3) for c in COND}}
compare = pd.DataFrame([
    cmp_rows("Mito area µm²", m_mito, a_mito, "median"),
    cmp_rows("Mito area µm²", m_mito, a_mito, "mean"),
    cmp_rows("LD area µm²",   m_ld,   a_ld,   "median"),
    cmp_rows("LD area µm²",   m_ld,   a_ld,   "mean"),
    cmp_rows("LD-mito contact µm", m_clen, a_clen, "median"),
    cmp_rows("LD-mito contact µm", m_clen, a_clen, "mean"),
    cmp_rows("% mito perim in contact", m_pct, a_pct, "mean"),
])
# reorder columns: metric, then manual block, then auto block
compare = compare[["metric"] + [f"{c} (manual)" for c in COND] + [f"{c} (auto)" for c in COND]]

# ---- Mito Number per Area of cell ----
# AUTO density uses the FULL IMAGE AREA as the denominator (cell assumed to fill
# the frame), so it is available for ALL images with no manual tracing.
#   frame = 2048 px * 11.1 nm/px = 22.7328 µm  ->  516.78 µm²
# MANUAL density uses the manually traced "AREA OF CELL/image" (a single-cell
# cytoplasm outline, 16-426 µm²). The denominators differ, so absolute manual vs
# auto values are NOT directly comparable — compare the trend across conditions.
RAW = {"Vehicle": "Vehicle/Raw_Dataset_Vehicle.xlsx",
       "1h GIP":  "GIP 1h/Raw_Dataset_1H GIP.xlsx",
       "ON GIP":  "GIP ON/Raw_Dataset_ON GIP.xlsx"}
def _parse_raw(df):
    arr = df.values; area = stem = None; n = 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if "AREA OF CELL" in str(arr[i, j]):
                for k in range(j+1, arr.shape[1]):
                    try: area = float(arr[i, k]); break
                    except: pass
    for v in df.astype(str).values.ravel():
        m = re.search(r"(HMAD [A-Za-z0-9 ]+?)\.tif", v)
        if m: stem = m.group(1).strip(); break
    hi = hj = None
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if str(arr[i, j]).strip() == "Mito #": hi, hj = i, j
    if hi is not None:
        exp = 1
        for i in range(hi+1, arr.shape[0]):
            try: x = float(arr[i, hj])
            except: x = None
            if x == exp: n = exp; exp += 1
            elif x is None or (isinstance(x, float) and np.isnan(x)): break
    return stem, area, n
def _auto_mito_n(stem, min_area=0.04):
    return objs[(objs.image == stem) & (objs.type == "mito") & (objs.area_um2 >= min_area)].shape[0]
# manual traced areas/counts keyed by image stem (only the traced images)
manual_trace = {}
for cond, f in RAW.items():
    try: xl = pd.ExcelFile(MAN/f)
    except Exception: continue
    for s in xl.sheet_names:
        stem, area, mn = _parse_raw(xl.parse(s, header=None))
        if stem and area: manual_trace[stem] = (cond, area, mn)
# per-image density over ALL images (auto = full image area)
mpa_rows = []
for img in sorted(summ["image"].unique()):
    cond = summ[summ["image"]==img]["condition"].iloc[0]
    an = _auto_mito_n(img)
    mt = manual_trace.get(img)
    mpa_rows.append({
        "condition": cond, "image": img,
        "auto_mito_n_filt": an,
        "image_area_um2": round(FRAME_BY_IMG.get(img, 0), 2),
        "auto_mito_per_image_area": round(an / FRAME_BY_IMG[img], 4),
        "traced_cell_area_um2": round(mt[1], 3) if mt else None,
        "manual_mito_n": mt[2] if mt else None,
        "manual_mito_per_traced_area": round(mt[2]/mt[1], 4) if mt else None,
    })
mpa_df = pd.DataFrame(mpa_rows)
mpa_avg = pd.DataFrame([
    {"metric": "Mito per area — AUTO (full image area, all images)",
     **{c: round(mpa_df[mpa_df.condition==c]["auto_mito_per_image_area"].mean(), 4) for c in COND}},
    {"metric": "Mito per area — MANUAL (traced cell area, 5 imgs)",
     **{c: round(mpa_df[mpa_df.condition==c]["manual_mito_per_traced_area"].dropna().mean(), 4) for c in COND}},
])
# 3-column (Vehicle | 1h GIP | ON GIP) per-image AUTO density, full image area
mpa_cols = cols_to_df({c: mpa_df[mpa_df.condition==c]["auto_mito_per_image_area"].tolist() for c in COND})
# add the auto (full-image-area) mito density to the Manual_vs_Auto sheet
compare = pd.concat([compare, pd.DataFrame([{
    "metric": "Mito per image area (auto, full frame)",
    **{f"{c} (manual)": round(mpa_df[mpa_df.condition==c]["manual_mito_per_traced_area"].dropna().mean(), 4) for c in COND},
    **{f"{c} (auto)":   round(mpa_df[mpa_df.condition==c]["auto_mito_per_image_area"].mean(), 4) for c in COND},
}])], ignore_index=True)

notes = pd.DataFrame({"Notes": [
    "HMAD Repeat 1 — automated segmentation, post-QC (hmadmodel / Cellpose fine-tuned on HMAD).",
    "Pipeline: MitoNet v1 mini + Cellpose 4 (HMAD-trained) + manual QC in napari + custom contact analysis.",
    "Dataset: 36 images (Vehicle / 1h GIP / ON GIP).",
    "Mito 'filtered' = area >= 0.04 µm² (matches smallest manual mito).",
    "PIXEL SIZE = per-image, from each TIFF's XResolution tag (images were acquired at different",
    "  magnifications, ~5-10 nm/px). Validated on HMAD R1: per-image scale gives mito median area",
    "  0.118 µm² vs manual 0.102 (a flat 11.1 nm/px gave 0.202, ~2x too large). Areas rescaled from",
    "  pixel counts; the earlier 11.1 nm/px workbooks were ~2x too big in area / ~1.4x in length.",
    "Contact tolerance: LD<->mito within 70 nm counts as contact.",
    "% mito perimeter in contact: unique mito-boundary pixels touching an LD / total mito-boundary",
    "  pixels, bounded 0-100% (fixed in 03_measure.py).",
    "Mito Number per Area of cell (see Mito_Number_Per_Area sheet):",
    "  - AUTO density = filtered mito count / FULL IMAGE AREA (cell assumed to fill the frame),",
    "    using each image's own pixel size (frame = (2048*nm_per_px/1000)^2 µm²).",
    "  - MANUAL density = manual mito count / the manually traced 'AREA OF CELL/image'",
    "    (single-cell outline, 16-426 µm²), only for the 5 traced images/condition.",
    "  - Denominators differ, so absolute auto vs manual values are NOT directly comparable;",
    "    compare the trend across conditions (Vehicle > 1h GIP > ON GIP in both).",
    "CAVEATS vs manual R1 (see Manual_vs_Auto sheet):",
    "  - Mito count, mito-per-area & contact length reproduce manual well.",
    "  - Mito area runs ~1.5-2x high; use median. A few Vehicle 'mitos' (veh1/2/3, IDs 1-6) were",
    "    hand-painted LD-sized objects in QC and inflate the mean.",
    "  - LD area diverges where cells have small droplets (1h GIP worst, Vehicle moderate): the",
    "    HMAD-trained model misses/merges small LDs, so LD number is under-counted & area over-estimated.",
    "    ON GIP (large unilocular LDs) matches manual well.",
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
print("Summary averages:")
print(avg_table.to_string(index=False))
print("\nManual vs Auto:")
print(compare.to_string(index=False))
