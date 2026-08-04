"""
08_merge_ld_masks.py — Union two LD instance-mask sets into one (mask-level ensemble).

base (A) takes priority (e.g. the HMAD model / QC'd masks). For every instance in
the second set (B, e.g. stock cpsam), if it mostly overlaps an existing A object it
is treated as a duplicate and dropped; otherwise its non-overlapping pixels are added
as a NEW instance. Result: A's objects + the extra objects only B found.

Pairs are matched by filename stem. Output mirrors A's folder layout so 03_measure
can run on it directly.

Usage:
  python 08_merge_ld_masks.py --base-root A --add-root B --out-root OUT \
         [--dup-overlap 0.3] [--min-add-px 50]
"""
import argparse
from pathlib import Path
import numpy as np, tifffile
from skimage.measure import regionprops

def merge(a, b, dup_overlap, min_add_px):
    out = a.astype(np.int32).copy()
    a_fg = a > 0
    nxt = int(out.max()) + 1
    added = 0
    for r in regionprops(b.astype(np.int32)):
        pix = b == r.label
        ov = (pix & a_fg).sum() / pix.sum()
        if ov > dup_overlap:
            continue                      # already detected by A -> skip
        free = pix & ~a_fg
        if free.sum() >= min_add_px:
            out[free] = nxt; nxt += 1; added += 1
    return out, added

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-root", required=True)
    ap.add_argument("--add-root",  required=True)
    ap.add_argument("--out-root",  required=True)
    ap.add_argument("--dup-overlap", type=float, default=0.3,
                    help="if a B object overlaps A foreground by more than this fraction, drop it")
    ap.add_argument("--min-add-px", type=int, default=50,
                    help="ignore B-only regions smaller than this (slivers)")
    args = ap.parse_args()
    A = Path(args.base_root); B = Path(args.add_root); OUT = Path(args.out_root)

    a_masks = {p.name[:-len("_ld.tif")]: p for p in A.rglob("*_ld.tif")}
    b_masks = {p.name[:-len("_ld.tif")]: p for p in B.rglob("*_ld.tif")}
    n_base = n_merged = n_added = 0
    for stem, ap_ in sorted(a_masks.items()):
        a = tifffile.imread(ap_)
        bp = b_masks.get(stem)
        rel = ap_.relative_to(A)
        outp = OUT / rel
        outp.parent.mkdir(parents=True, exist_ok=True)
        if bp is None:
            tifffile.imwrite(outp, a.astype(np.uint16)); continue
        b = tifffile.imread(bp)
        if b.shape != a.shape:
            tifffile.imwrite(outp, a.astype(np.uint16)); continue
        out, added = merge(a, b, args.dup_overlap, args.min_add_px)
        tifffile.imwrite(outp, out.astype(np.uint16))
        nb = len(np.unique(a)) - (1 if 0 in a else 0)
        nm = len(np.unique(out)) - (1 if 0 in out else 0)
        n_base += nb; n_merged += nm; n_added += added
    print(f"base LDs: {n_base}   merged LDs: {n_merged}   (+{n_added} added from B)")
    print(f"out: {OUT}")

if __name__ == "__main__":
    main()
