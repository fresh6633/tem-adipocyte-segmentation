# Automated TEM segmentation & contact-site analysis in adipocytes

Deep-learning pipeline for transmission electron micrographs of **hMADS** (white-like,
large unilocular lipid droplets) and **iBA** (brown, small multilocular droplets)
adipocytes. Segments mitochondria and lipid droplets, measures per-object
morphometrics, and quantifies LD–mitochondria and LD–LD membrane contact sites.

📖 **[Documentation site](https://fresh6633.github.io/tem-adipocyte-segmentation/)**

> **Note on data.** This repository contains **code only**. The electron micrographs,
> segmentation masks and result workbooks are unpublished and are excluded via
> `.gitignore`. Do not commit them.

---

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1 | `01_mito_inference.py` | Mitochondria segmentation (MitoNet v1-mini) |
| 2 | `02_ld_inference.py` | Lipid droplet segmentation (Cellpose 4 / CPSAM) |
| — | *manual QC in napari* | Hand-correct every mask before measurement |
| 3 | `03_measure.py` | Per-object morphometrics + contact sites (mirrored folder tree) |
| 3b | `03b_measure_from_masks.py` | Same, but pairs masks by filename (for flat / mismatched layouts) |
| 4 | `04_aggregate.py` | Concatenate per-image CSVs into master tables |
| 5 | `build_*_xlsx.py` | Build the final Excel workbooks |
| — | `ld_ld_analysis.py` | LD–LD ("fusion") contact analysis across datasets |

Optional model training: `05_train_cellpose_ld.py` (fine-tune CPSAM),
`06_prep_training_3reps.py` / `07_add_iba_to_training.py` (assemble training sets),
`08_merge_ld_masks.py` (union two mask sets).

## Configuration

Dataset locations are read from environment variables (see `paths.py`) so no
machine-specific paths live in the code. Set these once in your shell:

```bash
export TEM_DATA_ROOT="/path/to/EM data root"   # original images + manual data
export TEM_MASK_ROOT="$HOME/tem_masks"         # segmentation mask output
```

`TEM_DATA_ROOT` is expected to contain the per-cell-type folders, e.g.
`<TEM_DATA_ROOT>/HMADs EM/HMAD EM/Repeat 1/`. Scripts that take explicit
`--mask-root` / `--image-root` arguments ignore these and use the arguments.

## Models & parameters

| Task | Model | Settings |
|---|---|---|
| Mitochondria | `MitoNet_v1_mini` (empanada-napari) | `confidence = 0.3` |
| LD — hMADS | CPSAM fine-tuned on QC'd hMADS masks | `diameter = 300` px |
| LD — iBA | stock `cpsam` | `diameter = 200` px |
| LD–mito contact | custom (skimage) | 70 nm tolerance |
| LD–LD contact | custom (skimage) | 20 nm bridging tolerance |

Mitochondria below **0.04 µm²** are excluded (matches the smallest manually scored
mitochondrion).

### Pixel size — read per image

Pixel size is taken **per image** from each TIFF's `XResolution` tag (~5–13 nm/px;
images were acquired at different magnifications). Implausible tags (< 5 nm/px —
corrupted metadata) fall back to the dataset median. See `scale_util.py`.

This was validated against manual hMADS Repeat 1: per-image scaling reproduces the
manual mitochondrial median area (**0.118 vs 0.102 µm²**), whereas a single fixed
11.1 nm/px over-estimated all areas ~2×. **Both the measurement scale and the
contact-tolerance dilation are computed per image**, so 70 nm means 70 nm in every
image regardless of magnification.

### Contact-site definitions

- **Contact length** — mitochondrial boundary length apposed to a droplet, after
  resolving overlap (mitochondrion takes precedence) and dilating each droplet by the
  tolerance.
- **% of mitochondrial perimeter in contact** — *unique* mitochondrial boundary pixels
  touching a droplet ÷ total mitochondrial boundary pixels. Both counted the same way,
  so the ratio is a true fraction bounded 0–100 %.
- **% of MC forming LD-MC** — per image, the percentage of (filtered) mitochondria that
  form at least one droplet contact.

## Quickstart (Imperial CX3, PBS)

```bash
# 1. once — install the two conda envs (mitonet + cellpose)
bash setup_envs.sh

# 2. stage images on scratch
rsync -av 'path/to/Repeat 3/' $EPHEMERAL/tem_images/HMAD_Repeat_3/

# 3. submit segmentation (edit paths inside the .pbs first)
qsub run_hmad_r1.pbs
qstat -u $USER

# 4. pull masks back, QC in napari, then measure + aggregate
python 03_measure.py --input-root <images> --mask-root <masks> --contact-tolerance-nm 70
python 04_aggregate.py --mask-root <masks>
python build_iba_xlsx.py --mask-root <masks> --image-root <images> --out summary.xlsx
```

Two conda environments are required because `empanada` (MitoNet) and `cellpose`
have conflicting torch dependencies.

## Outputs

Per image: `<stem>_mito.tif`, `<stem>_ld.tif`, `<stem>_objects.csv`,
`<stem>_ld_mito_contacts.csv`, `<stem>_ld_ld_contacts.csv`.
Aggregated at the mask root: `all_objects.csv`, `all_ld_mito_contacts.csv`,
`per_image_summary.csv`, `per_condition_summary.csv`.

Final Excel workbooks contain per-condition averages, per-image summaries, full
distributions for each metric (Vehicle / 1h GIP / ON GIP columns), and
manual-vs-automated comparisons where ground truth exists.

> ⚠️ The `area_um2` column in the raw per-image CSVs is written at the fallback scale.
> The **xlsx workbooks are the source of truth** — the builders re-derive all physical
> units from pixel counts using the per-image scale.

## Practical notes

- **The hMADS-trained model does not transfer to iBA** — it detects ~6–11× fewer
  droplets than stock CPSAM on brown adipocytes. Use stock CPSAM for iBA.
- **A single combined hMADS+iBA model failed**: fine-tuning across both droplet
  morphologies collapsed detection on hMADS. Use one model per cell type, or union two
  mask sets with `08_merge_ld_masks.py`.
- **Always clear stale per-image CSVs before re-aggregating** — `04_aggregate.py` globs
  `*_objects.csv`, so orphaned files from previous runs get silently included.
- napari saves masks as `.tiff`; the pipeline expects `.tif`.

## Citation

- MitoNet — Conroy et al., empanada (*Cell Systems*).
- Cellpose-SAM — Stringer & Pachitariu.
