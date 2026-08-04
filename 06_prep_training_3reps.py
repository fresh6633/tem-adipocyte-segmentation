"""
06_prep_training_3reps.py — Assemble a flat Cellpose LD training set from the QC'd
masks of HMAD Repeats 1, 2 and 3.

Output layout (flat, no path-mirroring needed):
  <out>/images/<rep>__<stem>.tif      original TEM image
  <out>/masks/<rep>__<stem>_ld.tif    matching QC'd LD instance mask (>=1 LD)

Then train with:
  python 05_train_cellpose_ld.py --input-root <out>/images --mask-root <out>/masks ...
"""
import shutil
from pathlib import Path
import numpy as np, tifffile
from paths import HMAD_ROOT

HOME = Path.home()
ICLOUD = HMAD_ROOT
REPEATS = [
    ("r1", ICLOUD/"Repeat 1", HOME/"tem_masks/HMAD_Repeat_1_hmadmodel"),
    ("r2", ICLOUD/"Repeat 2", HOME/"tem_masks/HMAD_Repeat_2_hmadmodel"),
    ("r3", ICLOUD/"Repeat 3", HOME/"tem_masks/HMAD_Repeat_3"),
]
OUT = HOME/"tem_train_ld_3reps"

def safe(name):  # filesystem/HPC-friendly
    return name.replace(" ", "_")

def main():
    img_dir = OUT/"images"; msk_dir = OUT/"masks"
    img_dir.mkdir(parents=True, exist_ok=True); msk_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for rep, img_root, mask_root in REPEATS:
        n = skipped_nomask = skipped_empty = 0
        for img in sorted(img_root.rglob("*.tif")):
            rel = img.relative_to(img_root)
            mask_p = mask_root / rel.parent / f"{img.stem}_ld.tif"
            if not mask_p.exists():
                skipped_nomask += 1; continue
            m = tifffile.imread(mask_p)
            if m.max() < 1:
                skipped_empty += 1; continue
            base = f"{rep}__{safe(img.stem)}"
            shutil.copy2(img, img_dir/f"{base}.tif")
            shutil.copy2(mask_p, msk_dir/f"{base}_ld.tif")
            n += 1
        total += n
        print(f"{rep}: {n} pairs  (no-mask {skipped_nomask}, empty-mask {skipped_empty})")
    print(f"\nTOTAL training pairs: {total}")
    print(f"images: {img_dir}\nmasks:  {msk_dir}")

if __name__ == "__main__":
    main()
