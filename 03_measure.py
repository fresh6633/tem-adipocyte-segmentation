"""
03_measure.py — Extract per-object measurements and inter-organelle contacts.

Inputs (per image):
  - <stem>_mito.tif   (instance labels, uint16) — from 01_mito_inference.py
  - <stem>_ld.tif     (instance labels, uint16) — from 02_ld_inference.py

Outputs (per image, written next to the masks):
  - <stem>_objects.csv        — per-object measurements (one row per LD and per mito)
  - <stem>_ld_mito_contacts.csv — one row per (LD, mito) pair in contact
  - <stem>_ld_ld_contacts.csv   — one row per (LD_i, LD_j) pair in contact

Pixel scale: edit PIXEL_NM if your microscope is not at the assumed 11.1 nm/px.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import tifffile
from skimage.measure import regionprops, find_contours
from skimage.morphology import binary_dilation, disk
from scipy import ndimage as ndi

PIXEL_NM = 11.1                # nm per pixel; ~90 px/µm
CONTACT_TOLERANCE_NM = 70.0    # LD↔mito within this distance counts as contact

def measure_objects(mask, label_type, scale_um_per_px):
    """One row per instance with number, area, length, width, perimeter."""
    rows = []
    for p in regionprops(mask):
        rows.append({
            "type": label_type,
            "id": int(p.label),
            "area_px": int(p.area),
            "area_um2": p.area * (scale_um_per_px ** 2),
            "length_px": float(p.axis_major_length),
            "length_um": p.axis_major_length * scale_um_per_px,
            "width_px": float(p.axis_minor_length),
            "width_um": p.axis_minor_length * scale_um_per_px,
            "perimeter_px": float(p.perimeter),
            "perimeter_um": p.perimeter * scale_um_per_px,
            "centroid_y": float(p.centroid[0]),
            "centroid_x": float(p.centroid[1]),
        })
    return rows

def boundary_neighbours(label_mask):
    """For each instance, the set of neighbouring instance ids (4-connectivity)."""
    # Use a 1-pixel dilation; any other label seen in the dilated ring is a neighbour.
    pass  # not used directly — see contacts below.

def contacts(mask_a, mask_b, scale_um_per_px, same=False):
    """For each pair (id_a, id_b) of touching objects, return contact length in px / µm.

    Definition of contact length:
      number of boundary pixels of A whose 4-neighbours include a pixel of B.

    If `same=True`, mask_a==mask_b and we skip pairs where id_a >= id_b.
    """
    # Build (Ny, Nx) -> id mapping for each
    ny, nx = mask_a.shape
    # Pad to handle borders
    a = np.pad(mask_a, 1, mode='constant', constant_values=0)
    b = np.pad(mask_b, 1, mode='constant', constant_values=0)

    # For every pixel of A, check 4-neighbours in B (or A, if same)
    # Pixel is on boundary if (a>0) and any 4-neighbour has different a (or background)
    a_centre = a[1:-1, 1:-1]
    neigh = [
        (a[0:-2, 1:-1], b[0:-2, 1:-1]),
        (a[2:, 1:-1],   b[2:, 1:-1]),
        (a[1:-1, 0:-2], b[1:-1, 0:-2]),
        (a[1:-1, 2:],   b[1:-1, 2:]),
    ]

    pairs = {}
    for a_n, b_n in neigh:
        # candidate contact pixels: pixel of A facing a non-A pixel in B
        # if same: facing a different A id
        if same:
            mask_pair = (a_centre > 0) & (b_n > 0) & (a_centre != b_n)
        else:
            mask_pair = (a_centre > 0) & (b_n > 0)
        if not mask_pair.any():
            continue
        ids_a = a_centre[mask_pair]
        ids_b = b_n[mask_pair]
        # accumulate counts per (id_a, id_b)
        for ia, ib in zip(ids_a, ids_b):
            if same and ia >= ib:
                continue
            key = (int(ia), int(ib))
            pairs[key] = pairs.get(key, 0) + 1

    # Return list of dicts
    rows = []
    for (ia, ib), count in pairs.items():
        rows.append({
            "id_a": ia, "id_b": ib,
            "contact_length_px": count,
            "contact_length_um": count * scale_um_per_px,
        })
    return rows

def mito_boundary_contact(mito_mask, ld_mask):
    """Per (mito, ld): number of UNIQUE mito-boundary pixels touching that LD,
    plus the total number of mito-boundary pixels per mito.

    A "boundary pixel" is a mito pixel with at least one 4-neighbour that is not
    the same mito label. A boundary pixel is counted once per LD it touches (even
    if it touches across two directions). Because contact pixels are a subset of
    the mito's own boundary pixels and both are counted the SAME way, the ratio
    (contact / total) is a true fraction in [0, 1] — it cannot exceed 100%.
    """
    a = np.pad(mito_mask, 1, constant_values=0)
    b = np.pad(ld_mask,   1, constant_values=0)
    c = a[1:-1, 1:-1]
    up, dn, lf, rt = a[:-2,1:-1], a[2:,1:-1], a[1:-1,:-2], a[1:-1,2:]
    bu, bd, bl, br = b[:-2,1:-1], b[2:,1:-1], b[1:-1,:-2], b[1:-1,2:]
    is_bnd = (c > 0) & ((up != c) | (dn != c) | (lf != c) | (rt != c))

    total = {}
    if is_bnd.any():
        labs, cnts = np.unique(c[is_bnd], return_counts=True)
        total = {int(l): int(n) for l, n in zip(labs, cnts)}

    flat = np.arange(c.size).reshape(c.shape)
    pix, mid, lid = [], [], []
    for nb in (bu, bd, bl, br):
        t = is_bnd & (nb > 0)
        if t.any():
            pix.append(flat[t]); mid.append(c[t]); lid.append(nb[t])
    pair = {}
    if pix:
        import pandas as _pd
        df = _pd.DataFrame({"pix": np.concatenate(pix),
                            "mid": np.concatenate(mid),
                            "lid": np.concatenate(lid)}).drop_duplicates(["pix", "lid"])
        for (m_, l_), n in df.groupby(["mid", "lid"]).size().items():
            pair[(int(m_), int(l_))] = int(n)
    return pair, total

def per_mito_contact_summary(ld_mask, mito_mask, scale_um_per_px):
    """For each (LD, mito) contact: contact length + % of mito perimeter in contact.

    - contact_length: number of mito boundary pixels (4-conn, per-direction) facing
      the (dilated) LD, times the pixel scale. Kept as-is (validated against manual).
    - pct_mito_perim: fraction of the mito's boundary pixels that touch the LD,
      counted as UNIQUE boundary pixels (see mito_boundary_contact). This is a true
      fraction in [0, 100] and fixes the earlier unit mismatch (per-direction count
      over a skimage weighted-perimeter denominator) that produced spurious 100%+.
    """
    rows = contacts(mito_mask, ld_mask, scale_um_per_px, same=False)  # length (per-direction, mito side)
    pair_bnd, total_bnd = mito_boundary_contact(mito_mask, ld_mask)
    mito_perim = {int(p.label): p.perimeter for p in regionprops(mito_mask)}
    len_by_pair = {(int(r["id_a"]), int(r["id_b"])): r for r in rows}

    detailed = []
    for (mid, lid) in sorted(set(len_by_pair) | set(pair_bnd)):
        r = len_by_pair.get((mid, lid))
        clen_px = r["contact_length_px"] if r else pair_bnd.get((mid, lid), 0)
        tb = total_bnd.get(mid, 0)
        cb = pair_bnd.get((mid, lid), 0)
        pct = (cb / tb * 100.0) if tb > 0 else 0.0
        perim = mito_perim.get(mid, 0)
        detailed.append({
            "ld_id": lid,
            "mito_id": mid,
            "contact_length_px": clen_px,
            "contact_length_um": clen_px * scale_um_per_px,
            "mito_perimeter_px": perim,
            "mito_perimeter_um": perim * scale_um_per_px,
            "pct_mito_perim": round(pct, 4),
        })
    return detailed

def write_csv(rows, path, fieldnames=None):
    if not rows:
        Path(path).write_text("")
        return
    fn = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(rows)

def expand_ld_for_contact(ld_mask, mito_mask, tol_px):
    """Dilate each LD instance by tol_px so contacts within tol_px of a mito count.
    The dilated region only claims background pixels (not other LDs, not mitos).

    IMPORTANT: overlap with mito is resolved FIRST (mito wins), then dilation runs.
    Otherwise, a mito sitting inside an LD region (e.g. after QC where the LD outline
    was drawn over the mito) would have its entire interior counted as contact —
    yielding contact lengths >> mito perimeter.
    """
    # 1. Remove LD pixels that overlap with mito — mito takes precedence
    ld_out = ld_mask.copy()
    ld_out[mito_mask > 0] = 0
    if tol_px <= 0:
        return ld_out

    # 2. Dilate each remaining LD instance by tol_px into background only
    free = (ld_out == 0) & (mito_mask == 0)
    sel = disk(tol_px)
    for r in regionprops(ld_out):
        sub = (ld_out == r.label)
        dil = binary_dilation(sub, sel) & ~sub  # the new ring around the LD
        claim = dil & free
        ld_out[claim] = r.label
    return ld_out

def process_image(image_path, mito_path, ld_path, out_dir, scale_um_per_px,
                  contact_tol_px=0):
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    mito = tifffile.imread(mito_path)
    ld = tifffile.imread(ld_path)
    assert mito.shape == ld.shape, "mask shapes differ"

    # For per-object measurements: use the LD mask as Cellpose produced it,
    # with mito pixels removed so we don't double-count.
    ld_resolved = ld.copy()
    ld_resolved[mito > 0] = 0

    # For CONTACT counting only: optionally grow each LD by contact_tol_px so
    # LD↔mito within `contact_tol_px` pixels counts as a contact.
    ld_for_contact = expand_ld_for_contact(ld, mito, contact_tol_px) if contact_tol_px > 0 else ld_resolved

    # 1. Per-object measurements
    obj_rows = []
    obj_rows += measure_objects(ld_resolved, "LD", scale_um_per_px)
    obj_rows += measure_objects(mito, "mito", scale_um_per_px)
    write_csv(obj_rows, out_dir / f"{stem}_objects.csv")

    # 2. LD↔Mito contacts (with tolerance)
    lm_rows = per_mito_contact_summary(ld_for_contact, mito, scale_um_per_px)
    write_csv(lm_rows, out_dir / f"{stem}_ld_mito_contacts.csv")

    # 3. LD↔LD contacts (on resolved LD mask, no tolerance)
    ll_rows = contacts(ld_resolved, ld_resolved, scale_um_per_px, same=True)
    ll_rows = [{"ld_a": r["id_a"], "ld_b": r["id_b"],
                "contact_length_px": r["contact_length_px"],
                "contact_length_um": r["contact_length_um"]} for r in ll_rows]
    write_csv(ll_rows, out_dir / f"{stem}_ld_ld_contacts.csv")

    n_ld = len(np.unique(ld_resolved)) - (1 if 0 in np.unique(ld_resolved) else 0)
    n_mito = len(np.unique(mito)) - (1 if 0 in np.unique(mito) else 0)
    print(f"{stem}: {n_ld} LDs, {n_mito} mitos, "
          f"{len(lm_rows)} LD-mito contacts, {len(ll_rows)} LD-LD contacts")
    return {"image": stem, "n_ld": n_ld, "n_mito": n_mito,
            "n_ld_mito_contacts": len(lm_rows), "n_ld_ld_contacts": len(ll_rows)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", required=True, help="folder of original images")
    ap.add_argument("--mask-root",  required=True, help="folder of mask outputs (mirrors input-root)")
    ap.add_argument("--pixel-nm",   type=float, default=PIXEL_NM)
    ap.add_argument("--contact-tolerance-nm", type=float, default=CONTACT_TOLERANCE_NM,
                    help="LD↔mito within this distance counts as contact. 70 nm is typical "
                         "for adipocyte contact site analysis; set 0 for strict adjacency.")
    ap.add_argument("--fixed-pixel", action="store_true",
                    help="use --pixel-nm for ALL images instead of per-image XResolution")
    args = ap.parse_args()

    in_root = Path(args.input_root)
    mask_root = Path(args.mask_root)

    # Per-image pixel size from each TIFF's XResolution (images were acquired at
    # different magnifications). Both the measurement SCALE and the contact-tolerance
    # dilation (tol_px) are computed per image — a single tol_px baked at one scale
    # would make the physical contact tolerance wrong/inconsistent across images.
    scale_map = {}
    if not args.fixed_pixel:
        from scale_util import build_scale_map
        scale_map = build_scale_map(str(in_root))
        if scale_map:
            import numpy as _np
            print(f"per-image XResolution: median {_np.median(list(scale_map.values())):.2f} nm/px "
                  f"(fallback {args.pixel_nm})")
        else:
            print(f"no XResolution tags found; falling back to {args.pixel_nm} nm/px")

    images = sorted(in_root.rglob("*.tif"))
    summary = []
    for img in images:
        rel = img.relative_to(in_root)
        sub_out = mask_root / rel.parent
        mito_p = sub_out / f"{img.stem}_mito.tif"
        ld_p   = sub_out / f"{img.stem}_ld.tif"
        if not mito_p.exists() or not ld_p.exists():
            print(f"skipping {rel} (missing masks)")
            continue
        nm = scale_map.get(img.stem, args.pixel_nm)   # per-image nm/px
        scale = nm / 1000.0                            # µm/px
        tol_px = int(round(args.contact_tolerance_nm / nm))   # tolerance at THIS image's scale
        summary.append(process_image(img, mito_p, ld_p, sub_out, scale,
                                     contact_tol_px=tol_px))

    write_csv(summary, mask_root / "summary.csv")
    print(f"\nWrote summary: {mask_root/'summary.csv'}")

if __name__ == "__main__":
    main()
