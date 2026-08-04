"""
02_ld_inference.py — Batch Cellpose inference for lipid droplets.

Reads:   <input-root>/.../*.tif   (uint16 or uint8)
Writes:  <mask-root>/.../<stem>_ld.tif  (uint16 instance labels)
         <mask-root>/ld_counts.csv

Env: cellpose ('cellpose' conda env, Cellpose 4.x).
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import tifffile

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", required=True)
    ap.add_argument("--mask-root",  required=True)
    ap.add_argument("--diameter",   type=int, default=300,
                    help="LD diameter in pixels (300 worked best on HMAD R3)")
    ap.add_argument("--pretrained-model", default="cpsam",
                    help="model name ('cpsam') or full path to a fine-tuned .pt file")
    ap.add_argument("--use-gpu", action="store_true", default=True)
    args = ap.parse_args()

    from cellpose import models
    model = models.CellposeModel(gpu=args.use_gpu, pretrained_model=args.pretrained_model)
    print(f"cellpose device={model.device} diameter={args.diameter} model={args.pretrained_model}")

    in_root = Path(args.input_root)
    mask_root = Path(args.mask_root)
    images = sorted(in_root.rglob("*.tif"))
    print(f"found {len(images)} images")

    rows = []
    for i, p in enumerate(images, 1):
        rel = p.relative_to(in_root)
        out_dir = mask_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{p.stem}_ld.tif"

        try:
            raw = tifffile.imread(p)
            lo, hi = np.percentile(raw, [1, 99])
            img8 = np.clip((raw.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
            t0 = time.time()
            masks, _, _ = model.eval(img8, diameter=args.diameter)
            dt = time.time() - t0
            n = int(masks.max())
            tifffile.imwrite(out, masks.astype(np.uint16))
            note = "ok" if dt > 2 else "WARN-fast"   # <2s on GPU usually means inference short-circuited
            print(f"[{i}/{len(images)}] {rel}: {n} LDs in {dt:.1f}s [{note}]", flush=True)
            rows.append({"image": str(rel), "n_ld": n, "seconds": round(dt, 1), "status": note})
        except Exception as e:
            print(f"[{i}/{len(images)}] {rel}: FAILED — {type(e).__name__}: {e}", flush=True)
            rows.append({"image": str(rel), "n_ld": -1, "seconds": -1, "status": f"ERROR:{type(e).__name__}"})

    mask_root.mkdir(parents=True, exist_ok=True)
    with open(mask_root / "ld_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "n_ld", "seconds", "status"])
        w.writeheader(); w.writerows(rows)
    print(f"done. csv: {mask_root/'ld_counts.csv'}")
    n_zero = sum(1 for r in rows if r["n_ld"] == 0)
    n_fast = sum(1 for r in rows if r.get("status") == "WARN-fast")
    n_err  = sum(1 for r in rows if str(r.get("status","")).startswith("ERROR"))
    print(f"Summary: {len(rows)} total, {n_zero} with 0 LDs, {n_fast} suspiciously fast, {n_err} errors")

if __name__ == "__main__":
    main()
