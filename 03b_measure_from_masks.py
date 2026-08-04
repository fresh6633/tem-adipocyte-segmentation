"""
03b_measure_from_masks.py — Run the 03_measure pipeline directly on a mask folder
that contains paired <stem>_ld.tif and <stem>_mito.tif (no original images needed,
and no path-mirroring required). Used for iBA, whose QC folder layout differs from
the source-image layout.

Outputs the same per-image CSVs as 03_measure.py, written next to the masks, so
04_aggregate.py works unchanged.
"""
import argparse, importlib.util
from pathlib import Path

def load_measure():
    spec = importlib.util.spec_from_file_location(
        "measure03", str(Path(__file__).with_name("03_measure.py")))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-root", required=True)
    ap.add_argument("--image-root", default=None,
                    help="original images, for per-image pixel size from XResolution. "
                         "If omitted, --pixel-nm is used for all images (NOT recommended).")
    ap.add_argument("--pixel-nm", type=float, default=11.1, help="fallback nm/px")
    ap.add_argument("--contact-tolerance-nm", type=float, default=70.0)
    ap.add_argument("--exclude", nargs="*", default=["_setaside", "_strays", "_spurious"])
    args = ap.parse_args()
    m = load_measure()
    root = Path(args.mask_root)

    # Per-image pixel size: SCALE and contact tolerance (tol_px) are both per image.
    scale_map = {}
    if args.image_root:
        from scale_util import build_scale_map
        scale_map = build_scale_map(args.image_root)
        import numpy as _np
        print(f"per-image XResolution from {args.image_root}: "
              f"median {_np.median(list(scale_map.values())):.2f} nm/px (fallback {args.pixel_nm})")
    else:
        print(f"WARNING: no --image-root; using flat {args.pixel_nm} nm/px for all images")

    summary = []
    for ldp in sorted(root.rglob("*_ld.tif")):
        if any(x in ldp.parts for x in args.exclude):
            continue
        stem = ldp.name[:-len("_ld.tif")]
        mitop = ldp.parent / f"{stem}_mito.tif"
        if not mitop.exists():
            print(f"skip {ldp.relative_to(root)} (no mito)"); continue
        nm = scale_map.get(stem, args.pixel_nm)
        scale = nm / 1000.0
        tol_px = int(round(args.contact_tolerance_nm / nm))   # tolerance at THIS image's scale
        fake_img = ldp.parent / f"{stem}.tif"   # only .stem + out_dir are used
        summary.append(m.process_image(fake_img, mitop, ldp, ldp.parent, scale,
                                       contact_tol_px=tol_px))
    m.write_csv(summary, root / "summary.csv")
    print(f"\nmeasured {len(summary)} images -> {root/'summary.csv'}")

if __name__ == "__main__":
    main()
