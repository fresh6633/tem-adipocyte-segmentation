# Automated TEM segmentation & contact-site analysis in adipocytes

Code for segmenting mitochondria and lipid droplets in transmission electron
micrographs of **hMADS** and **iBA** adipocytes, measuring per-object
morphometrics, and quantifying LD–mitochondria and LD–LD contact sites.

📖 [Documentation site](https://fresh6633.github.io/tem-adipocyte-segmentation/)

> Code only — electron micrographs, masks and result workbooks are unpublished
> and excluded via `.gitignore`.

## Scripts

| Script | Purpose |
|---|---|
| `01_mito_inference.py` | Mitochondria segmentation (MitoNet v1-mini) |
| `02_ld_inference.py` | Lipid droplet segmentation (Cellpose 4 / CPSAM) |
| `03_measure.py` | Per-object measurements + contact sites |
| `03b_measure_from_masks.py` | As above, pairing masks by filename |
| `04_aggregate.py` | Combine per-image CSVs into master tables |
| `build_hmad_*_xlsx.py`, `build_iba_xlsx.py` | Build the Excel summary workbooks |
| `ld_ld_analysis.py` | LD–LD ("fusion") contact analysis |
| `05_train_cellpose_ld.py` | Fine-tune CPSAM on QC'd droplet masks |
| `06_prep_training_3reps.py`, `07_add_iba_to_training.py` | Assemble training sets |
| `08_merge_ld_masks.py` | Union two mask sets |
| `scale_util.py`, `paths.py` | Per-image pixel size; dataset locations |
| `*.pbs`, `setup_envs.sh` | HPC job scripts and environment setup |

## Usage

```bash
bash setup_envs.sh                      # once — create the two conda envs

export TEM_DATA_ROOT="/path/to/EM data"
export TEM_MASK_ROOT="$HOME/tem_masks"

python 01_mito_inference.py --input-root <images> --mask-root <masks> --use-gpu
python 02_ld_inference.py   --input-root <images> --mask-root <masks> --diameter 300

# manual QC of every mask in napari, then:
python 03_measure.py   --input-root <images> --mask-root <masks> --contact-tolerance-nm 50
python 04_aggregate.py --mask-root <masks>
python build_iba_xlsx.py --mask-root <masks> --image-root <images> --out summary.xlsx
```

On HPC, submit with `qsub run_hmad_r1.pbs` (edit the paths inside first).

## Key settings

- Mitochondria: MitoNet v1-mini, `confidence 0.3`; objects < 0.04 µm² excluded
- Lipid droplets: CPSAM — `diameter 300` (hMADS, fine-tuned model) / `200` (iBA, stock)
- Contacts: 50 nm tolerance (LD–mito), 20 nm (LD–LD)
- Pixel size read per image from each TIFF's `XResolution` tag

Two conda environments are needed — `empanada` (MitoNet) and `cellpose` have
conflicting torch dependencies.

## Built on

[MitoNet / empanada](https://github.com/volume-em/empanada-napari) ·
[Cellpose](https://github.com/MouseLand/cellpose) ·
[napari](https://napari.org) · scikit-image
