"""Build an auto-only iBA summary xlsx (no manual data for R2/R3).

Usage:
  python build_iba_xlsx.py --mask-root <iBA_Repeat_N_stockcpsam> --out <path.xlsx> \
         --label "iBA Repeat N" --pixel-nm 11.1
"""
import argparse, glob
import pandas as pd, numpy as np
from pathlib import Path
import tifffile

COND = ["Vehicle", "1h GIP", "ON GIP"]
MAP  = {"Veh": "Vehicle", "GIP 1h": "1h GIP", "GIP ON": "ON GIP"}

def build_scale_map(image_root, clamp_min=5.0):
    """stem -> nm/px from each image's XResolution tag (validated vs HMAD manual).
    Implausible tags (< clamp_min nm/px = corrupted metadata) -> median of valid."""
    sm = {}
    for p in glob.glob(f"{image_root}/**/*.tif", recursive=True):
        try:
            with tifffile.TiffFile(p) as t:
                n, d = t.pages[0].tags['XResolution'].value
                sm[Path(p).stem] = 1e7 / (n / d)
        except Exception:
            pass
    valid = [v for v in sm.values() if v >= clamp_min]
    med = float(np.median(valid)) if valid else 7.86
    bad = [k for k, v in sm.items() if v < clamp_min]
    if bad:
        print(f"  clamp: {len(bad)} image(s) <{clamp_min} nm/px -> median {med:.2f}: {bad}")
    return {k: (v if v >= clamp_min else med) for k, v in sm.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="iBA")
    ap.add_argument("--image-root", required=True,
                    help="original images for this repeat; per-image nm/px read from XResolution")
    ap.add_argument("--kind", default="iBA", help="dataset kind for README wording (iBA / HMAD)")
    ap.add_argument("--add-perim-sheet", action="store_true",
                    help="also write Pct_Mito_Perim_In_Contact + Pct_Mitos_With_LD_Contact (HMAD format)")
    args = ap.parse_args()
    R = Path(args.mask_root)

    objs = pd.read_csv(R/"all_objects.csv");          objs["condition"] = objs["condition"].replace(MAP)
    lm   = pd.read_csv(R/"all_ld_mito_contacts.csv"); lm["condition"]   = lm["condition"].replace(MAP)
    summ = pd.read_csv(R/"per_image_summary.csv");    summ["condition"] = summ["condition"].replace(MAP)

    # ---- per-image pixel size from XResolution, rescale from pixel counts ----
    scale = build_scale_map(args.image_root)               # stem -> nm/px
    med = np.median(list(scale.values())) if scale else 7.86
    def s_um(img):  # µm/px for an image (fallback = median)
        return scale.get(img, med) / 1000.0
    so = objs["image"].map(lambda i: s_um(i))
    objs["area_um2"]      = objs["area_px"]      * so**2
    objs["length_um"]     = objs["length_px"]    * so
    objs["width_um"]      = objs["width_px"]     * so
    objs["perimeter_um"]  = objs["perimeter_px"] * so
    sl = lm["image"].map(lambda i: s_um(i))
    lm["contact_length_um"] = lm["contact_length_px"] * sl
    lm["mito_perimeter_um"] = lm["mito_perimeter_px"] * sl
    # per-image full-frame area (µm²) for mito-per-area
    frame_um2 = {img: (2048 * scale.get(img, med) / 1000.0) ** 2 for img in summ["image"].unique()}
    print(f"pixel size: per-image from XResolution; median {med:.2f} nm/px; "
          f"{sum(1 for i in summ['image'].unique() if i not in scale)} images used fallback")

    def cols_to_df(by):
        mx = max([len(by.get(c, [])) for c in COND] + [0])
        return pd.DataFrame({c: list(by.get(c, [])) + [None]*(mx-len(by.get(c, []))) for c in COND})

    def per_image_mito_count(min_area=0.0):
        out = {c: [] for c in COND}
        for c in COND:
            for img in sorted(summ[summ.condition==c]["image"].unique()):
                out[c].append(objs[(objs.condition==c)&(objs.image==img)&(objs.type=="mito")&(objs.area_um2>=min_area)].shape[0])
        return cols_to_df(out)
    mito_num = per_image_mito_count(0.0); mito_num_filt = per_image_mito_count(0.04)

    def areas(label, ma=0.0):
        return cols_to_df({c: objs[(objs.condition==c)&(objs.type==label)&(objs.area_um2>=ma)]["area_um2"].sort_values(ascending=False).tolist() for c in COND})
    mito_area = areas("mito"); mito_area_filt = areas("mito",0.04); ld_area = areas("LD")
    def dims(label,col):
        return cols_to_df({c: objs[(objs.condition==c)&(objs.type==label)][col].sort_values(ascending=False).tolist() for c in COND})
    mito_len=dims("mito","length_um"); mito_wid=dims("mito","width_um")
    ld_len=dims("LD","length_um"); ld_wid=dims("LD","width_um")
    contact_len=cols_to_df({c: lm[lm.condition==c]["contact_length_um"].sort_values(ascending=False).tolist() for c in COND})

    # "% of MC that forms LD-MC" = per image, % of mitochondria that form an LD-mito
    # contact = (# mitos with >=1 LD contact) / (# mitos, filtered >=0.04 µm²) * 100.
    def pct_mc_forming():
        out={c:[] for c in COND}
        for c in COND:
            for img in sorted(summ[summ.condition==c]["image"].unique()):
                nmf=objs[(objs.condition==c)&(objs.image==img)&(objs.type=="mito")&(objs.area_um2>=0.04)].shape[0]
                nmc=lm[(lm.condition==c)&(lm.image==img)]["mito_id"].nunique()
                out[c].append(round(nmc/nmf*100,3) if nmf else 0)
        return out
    pct_mc=pct_mc_forming(); pct_mc_cols=cols_to_df(pct_mc)
    # HMAD-format extra sheets: per-contact perimeter fraction, and per-image % mitos in contact
    pct_perim_cols=cols_to_df({c: lm[lm.condition==c]["pct_mito_perim"].sort_values(ascending=False).tolist() for c in COND})
    pct_mc_per_image=cols_to_df(pct_mc)  # same per-image values, kept as a distinct named sheet

    def mpa():
        out={c:[] for c in COND}
        for c in COND:
            for img in sorted(summ[summ.condition==c]["image"].unique()):
                n=objs[(objs.condition==c)&(objs.image==img)&(objs.type=="mito")&(objs.area_um2>=0.04)].shape[0]
                out[c].append(round(n/frame_um2[img],4))
        return out
    mpa_auto=mpa(); mpa_cols=cols_to_df(mpa_auto)

    def m(df): return {c: round(df[c].dropna().astype(float).mean(),4) if df[c].notna().any() else None for c in COND}
    avg = pd.DataFrame([
        {"metric":"Mito count per image (no filter)", **m(mito_num)},
        {"metric":"Mito count per image (>=0.04 µm²)", **m(mito_num_filt)},
        {"metric":"Mito mean area µm² (>=0.04)", **m(mito_area_filt)},
        {"metric":"Mito median area µm² (>=0.04)", **{c: round(pd.to_numeric(mito_area_filt[c]).median(),4) if mito_area_filt[c].notna().any() else None for c in COND}},
        {"metric":"Mito mean length µm", **m(mito_len)},
        {"metric":"Mito mean width µm", **m(mito_wid)},
        {"metric":"LD count per image", **{c: round(objs[(objs.condition==c)&(objs.type=="LD")].groupby("image").size().mean(),2) if not objs[(objs.condition==c)&(objs.type=="LD")].empty else None for c in COND}},
        {"metric":"LD mean area µm²", **m(ld_area)},
        {"metric":"LD median area µm²", **{c: round(pd.to_numeric(ld_area[c]).median(),4) if ld_area[c].notna().any() else None for c in COND}},
        {"metric":"LD mean length µm", **m(ld_len)},
        {"metric":"LD mean width µm", **m(ld_wid)},
        {"metric":"Mean LD-mito contact length µm", **m(contact_len)},
        {"metric":"Mean % of MC that forms LD-MC", **{c: round(np.mean(pct_mc[c]),4) if pct_mc[c] else None for c in COND}},
        {"metric":"Mito per image area (full frame)", **{c: round(np.mean(mpa_auto[c]),4) if mpa_auto[c] else None for c in COND}},
    ])

    per_img=[]
    for img in sorted(summ["image"].unique()):
        c=summ[summ.image==img]["condition"].iloc[0]
        nmf=objs[(objs.image==img)&(objs.type=="mito")&(objs.area_um2>=0.04)].shape[0]
        nld=objs[(objs.image==img)&(objs.type=="LD")].shape[0]
        nmc=lm[lm.image==img]["mito_id"].nunique()
        mla=objs[(objs.image==img)&(objs.type=="LD")]["area_um2"].mean()
        mma=objs[(objs.image==img)&(objs.type=="mito")&(objs.area_um2>=0.04)]["area_um2"].mean()
        mc=lm[lm.image==img]["contact_length_um"].mean()
        per_img.append({"image":img,"condition":c,
            "n_mito_raw":objs[(objs.image==img)&(objs.type=="mito")].shape[0],"n_mito_filt":nmf,"n_ld":nld,
            "n_ld_mito_contacts":lm[lm.image==img].shape[0],"n_mitos_in_contact":nmc,
            "pct_mitos_in_contact":round(nmc/nmf*100,2) if nmf else 0,
            "mito_per_image_area":round(nmf/frame_um2[img],4),
            "mean_mito_area_um2_filt":round(mma,3) if pd.notna(mma) else None,
            "mean_ld_area_um2":round(mla,3) if pd.notna(mla) else None,
            "mean_contact_length_um":round(mc,3) if pd.notna(mc) else None})
    per_img_df=pd.DataFrame(per_img)

    notes=pd.DataFrame({"Notes":[
        f"{args.label} — automated segmentation, post-QC (stock cpsam LD + MitoNet mito, QC'd in napari).",
        "Pipeline: Cellpose 4 (stock cpsam) LD + MitoNet v1 mini + manual QC + custom contact analysis.",
        f"AUTO-ONLY: no manual data for this {args.kind} set, so no Manual_vs_Auto sheet.",
        f"PIXEL SCALE = per-image, read from each TIFF's XResolution tag (median {med:.2f} nm/px).",
        "  This was validated on HMAD R1: per-image XResolution makes auto mito median area = 0.118 µm²",
        "  vs manual 0.102 (a flat 11.1 nm/px gave 0.202, ~2x too large). Images vary 5-10 nm/px",
        "  because they were acquired at different magnifications; a single value is wrong.",
        "Mito 'filtered' = area >= 0.04 µm². Contact tolerance 70 nm (per-image tol_px).",
        "'% of MC that forms LD-MC' = per image, % of mitochondria (filtered) that form >=1 LD-mito",
        "  contact = (mitos with a contact) / (filtered mitos) * 100. (Replaces the earlier per-contact",
        "  perimeter-fraction metric, which was a different quantity.)",
        "Mito per image area = filtered mito count / full image area (cell assumed to fill frame).",
        "QC cleanup applied: duplicate masks across condition folders removed (g/o/v naming);",
        "  missing mito filled from auto MitoNet where the QC mito was absent; R3 'adipo2v2/v3'",
        "  (mislabeled, absent from source images) set aside.",
    ]})

    with pd.ExcelWriter(args.out, engine="openpyxl") as w:
        notes.to_excel(w, sheet_name="README", index=False)
        avg.to_excel(w, sheet_name="Summary_averages", index=False)
        per_img_df.to_excel(w, sheet_name="Per_image_summary", index=False)
        mpa_cols.to_excel(w, sheet_name="Mito_Number_Per_Area", index=False)
        mito_num.to_excel(w, sheet_name="Mito_Number", index=False)
        mito_num_filt.to_excel(w, sheet_name="Mito_Number_filtered", index=False)
        mito_area.to_excel(w, sheet_name="Mito_Area", index=False)
        mito_area_filt.to_excel(w, sheet_name="Mito_Area_filtered", index=False)
        mito_len.to_excel(w, sheet_name="Mito_Length", index=False)
        mito_wid.to_excel(w, sheet_name="Mito_Width", index=False)
        ld_area.to_excel(w, sheet_name="LD_Area", index=False)
        ld_len.to_excel(w, sheet_name="LD_Length", index=False)
        ld_wid.to_excel(w, sheet_name="LD_Width", index=False)
        contact_len.to_excel(w, sheet_name="LD_Mito_Contact_Length", index=False)
        pct_mc_cols.to_excel(w, sheet_name="Pct_MC_Forming_LD-MC", index=False)
        if args.add_perim_sheet:
            pct_perim_cols.to_excel(w, sheet_name="Pct_Mito_Perim_In_Contact", index=False)
    print(f"wrote {args.out}")
    print(avg.to_string(index=False))

if __name__ == "__main__":
    main()
