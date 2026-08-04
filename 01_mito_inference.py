"""
01_mito_inference.py — Batch MitoNet inference over a folder tree of TEM images.

Reads:   <input-root>/.../*.tif   (uint16 or uint8)
Writes:  <mask-root>/.../<stem>_mito.tif  (uint16 instance labels)
         <mask-root>/mito_counts.csv

Env: empanada-napari ('mitonet' conda env).
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import tifffile

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", required=True)
    ap.add_argument("--mask-root",  required=True)
    ap.add_argument("--confidence", type=float, default=0.3)
    ap.add_argument("--model", default="MitoNet_v1_mini",
                    choices=["MitoNet_v1_mini", "MitoNet_v1"])
    ap.add_argument("--use-gpu", action="store_true")
    args = ap.parse_args()

    from empanada_napari.utils import get_configs
    from empanada.config_loaders import read_yaml
    from empanada_napari.inference import Engine2d

    cfg = read_yaml(get_configs()[args.model])
    engine = Engine2d(cfg, inference_scale=1,
                      confidence_thr=args.confidence, use_gpu=args.use_gpu)
    print(f"model={args.model} conf={args.confidence} gpu={args.use_gpu}")

    in_root = Path(args.input_root)
    mask_root = Path(args.mask_root)
    images = sorted(in_root.rglob("*.tif"))
    print(f"found {len(images)} images")

    rows = []
    for i, p in enumerate(images, 1):
        rel = p.relative_to(in_root)
        out_dir = mask_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{p.stem}_mito.tif"

        raw = tifffile.imread(p)
        lo, hi = np.percentile(raw, [1, 99])
        img8 = np.clip((raw.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

        t0 = time.time()
        seg = engine.infer(img8)
        dt = time.time() - t0
        n = int(len(np.unique(seg)) - 1)
        tifffile.imwrite(out, seg.astype(np.uint16))
        print(f"[{i}/{len(images)}] {rel}: {n} mitos in {dt:.1f}s", flush=True)
        rows.append({"image": str(rel), "n_mito": n, "seconds": round(dt, 1)})

    mask_root.mkdir(parents=True, exist_ok=True)
    with open(mask_root / "mito_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "n_mito", "seconds"])
        w.writeheader(); w.writerows(rows)
    print(f"done. csv: {mask_root/'mito_counts.csv'}")

if __name__ == "__main__":
    main()
