"""
05_train_cellpose_ld.py — Fine-tune Cellpose `cpsam` on QC'd LD masks.

Default: train on HMAD Repeat 3 QC'd LD masks, save model as `hmad_ld_cpsam`.

Inputs (same convention as our pipeline):
  <input-root>/.../*.tif           # original TEM images
  <mask-root>/.../<stem>_ld.tif    # matching LD instance masks (QC'd)

Output:
  <save-path>/<model-name>          # Cellpose .pt model file

Use the trained model in 02_ld_inference.py by passing:
  --pretrained-model <save-path>/<model-name>
"""
import argparse, random, time
from pathlib import Path
import numpy as np, tifffile
from cellpose import models, train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", required=True, action="append",
                    help="folder of original images (repeatable; pair each with a --mask-root in order)")
    ap.add_argument("--mask-root",  required=True, action="append",
                    help="folder with <stem>_ld.tif masks mirroring the matching --input-root (repeatable)")
    ap.add_argument("--save-path",  default=str(Path.home()/"cellpose_models"))
    ap.add_argument("--model-name", default="hmad_ld_cpsam")
    ap.add_argument("--pretrained", default="cpsam", help="base model to fine-tune from")
    ap.add_argument("--n-epochs",   type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--test-fraction", type=float, default=0.2, help="fraction of images held out for validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-gpu", action="store_true", default=True)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)

    if len(args.input_root) != len(args.mask_root):
        raise SystemExit(f"need equal numbers of --input-root ({len(args.input_root)}) "
                         f"and --mask-root ({len(args.mask_root)})")
    save_path = Path(args.save_path); save_path.mkdir(parents=True, exist_ok=True)

    # Build (image, mask) pairs across ALL repeat roots — only where both exist
    # and the mask has >= 1 LD.
    pairs = []
    for in_r, mask_r in zip(args.input_root, args.mask_root):
        in_root = Path(in_r); mask_root = Path(mask_r)
        n_root = 0
        for img in sorted(in_root.rglob("*.tif")):
            rel = img.relative_to(in_root)
            mask_p = mask_root / rel.parent / f"{img.stem}_ld.tif"
            if not mask_p.exists():
                continue
            m = tifffile.imread(mask_p)
            if m.max() < 1:
                print(f"  skipping {in_root.name}/{rel} (no LDs in mask)")
                continue
            pairs.append((img, mask_p)); n_root += 1
        print(f"  {in_root.name}: {n_root} pairs")
    print(f"found {len(pairs)} training pairs total")
    if len(pairs) < 10:
        raise SystemExit("not enough training pairs (need >=10)")

    # Split into train/test
    random.shuffle(pairs)
    n_test = max(2, int(round(len(pairs) * args.test_fraction)))
    test_pairs  = pairs[:n_test]
    train_pairs = pairs[n_test:]
    print(f"split: {len(train_pairs)} train / {len(test_pairs)} test")

    def load_pair(img_p, mask_p):
        raw = tifffile.imread(img_p)
        # match preprocessing in 02_ld_inference.py
        lo, hi = np.percentile(raw, [1, 99])
        img8 = np.clip((raw.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        mask = tifffile.imread(mask_p).astype(np.uint16)
        return img8, mask

    train_data, train_labels = [], []
    for img_p, mask_p in train_pairs:
        i, l = load_pair(img_p, mask_p)
        train_data.append(i); train_labels.append(l)

    test_data, test_labels = [], []
    for img_p, mask_p in test_pairs:
        i, l = load_pair(img_p, mask_p)
        test_data.append(i); test_labels.append(l)

    print(f"loaded. image shapes: {set(i.shape for i in train_data)}")

    # Load pretrained model (cpsam)
    print(f"loading pretrained model: {args.pretrained}")
    model = models.CellposeModel(gpu=args.use_gpu, pretrained_model=args.pretrained)
    print(f"device: {model.device}")

    # Fine-tune
    t0 = time.time()
    print(f"training: {args.n_epochs} epochs, batch={args.batch_size}, lr={args.learning_rate}")
    print(f"model will be saved to: {save_path/args.model_name}")
    train.train_seg(
        model.net,
        train_data=train_data,
        train_labels=train_labels,
        test_data=test_data,
        test_labels=test_labels,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_path=str(save_path),
        model_name=args.model_name,
        save_every=20,
        normalize=True,
        min_train_masks=1,
    )
    dt = time.time() - t0
    print(f"\ndone in {dt/60:.1f} min")
    print(f"trained model: {save_path/args.model_name}")
    print(f"to use it in 02_ld_inference.py, edit:")
    print(f"  model = models.CellposeModel(gpu=True, pretrained_model='{save_path/args.model_name}')")

if __name__ == "__main__":
    main()
