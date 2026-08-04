"""
07_add_iba_to_training.py — Add iBA (stock-cpsam) LD pairs to the existing flat
HMAD training set, producing a combined HMAD+iBA training set for one model that
works on both cell types.

Pairs are matched by FILENAME STEM (robust to differing folder structures between
the iCloud images and the HPC-derived masks). iBA labels are the stock-cpsam masks
(best available; NOT hand-QC'd — the combined model learns cpsam's iBA behaviour).

Appends into ~/tem_train_ld_3reps/{images,masks} alongside the 97 HMAD pairs.
"""
import shutil
from pathlib import Path
import numpy as np, tifffile
from paths import DATA_ROOT

HOME = Path.home()
ROOT = DATA_ROOT
IBA = [
    ("iba2", ROOT/"EM iBA 25.02.26/Repeat 2", HOME/"tem_masks/iBA_Repeat_2_stockcpsam"),
    ("iba3", ROOT/"EM iBA 25.02.26/Repeat 3", HOME/"tem_masks/iBA_Repeat_3_stockcpsam"),
]
OUT = HOME/"tem_train_ld_3reps"   # existing flat HMAD set; we append iBA here

def safe(name): return name.replace(" ", "_")

def main():
    img_dir = OUT/"images"; msk_dir = OUT/"masks"
    img_dir.mkdir(parents=True, exist_ok=True); msk_dir.mkdir(parents=True, exist_ok=True)
    n_hmad = len(list(img_dir.glob("r[123]__*.tif")))
    print(f"existing HMAD images in {img_dir}: {n_hmad}")
    total = 0
    for rep, img_root, mask_root in IBA:
        # index images and masks by stem
        imgs = {p.stem: p for p in img_root.rglob("*.tif")}
        masks = {p.name[:-len('_ld.tif')]: p for p in mask_root.rglob("*_ld.tif")}
        n = no_img = empty = 0
        for stem, mask_p in sorted(masks.items()):
            img_p = imgs.get(stem)
            if img_p is None:
                no_img += 1; continue
            m = tifffile.imread(mask_p)
            if m.max() < 1:
                empty += 1; continue
            base = f"{rep}__{safe(stem)}"
            shutil.copy2(img_p,  img_dir/f"{base}.tif")
            shutil.copy2(mask_p, msk_dir/f"{base}_ld.tif")
            n += 1
        total += n
        print(f"{rep}: {n} pairs added  (no-image {no_img}, empty-mask {empty})")
    print(f"\niBA pairs added: {total}")
    print(f"combined total pairs now: {len(list(img_dir.glob('*.tif')))}")
    print(f"dir: {OUT}")

if __name__ == "__main__":
    main()
