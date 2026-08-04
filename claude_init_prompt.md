# Project context — paste this as your first Claude message on Imperial CX3

I'm running a TEM segmentation + contact analysis pipeline on adipocyte
electron microscopy data. The repo is at `~/hpc_pipeline/` on CX3.
See `README.md` for full details.

## Environment

- Cluster: **Imperial CX3** (`login.cx3.hpc.imperial.ac.uk`)
- Scheduler: **PBS Pro** (`qsub`, `qstat`, `qdel`)
- Conda: `module load tools/prod && module load anaconda3/personal` (or system anaconda3)
- Scratch: `$EPHEMERAL` (deleted after 30 days — fine for inputs/outputs of this run)
- Home: `$HOME` (small quota — code lives here, big data lives in `$EPHEMERAL`)
- GPU types: L40S available; 1 GPU is more than enough for this job
- Internet on compute nodes: yes (HTTP proxy), but I've pre-cached all model weights to `~/.empanada`

## What's already validated locally (M1 Mac)

| Step | Locked parameters | Validation |
|---|---|---|
| Mito segmentation | MitoNet_v1_mini, conf=0.3, 1–99 percentile uint8 normalization | 92% mean recall on 8 manual GT images |
| LD segmentation | Cellpose 4 `cpsam`, `diameter=300` | 46 vs 43 manual on test image |
| Contacts | Python/skimage 4-connectivity boundary, mito-precedence overlap resolution | end-to-end test passed locally |

## What I want done here

1. **Verify setup**: confirm conda env modules load on this cluster, confirm `qsub` resources requested in `run_pipeline.pbs` will run on the available GPU partition.
2. **Run `setup_envs.sh`** on the login node (~15 min). Creates `mitonet` and `cellpose` envs and pre-caches weights.
3. **Stage data**: I've rsynced 32 HMAD Repeat 3 TEMs to `$EPHEMERAL/tem_images/HMAD_Repeat_3/`. Confirm they're there.
4. **Submit** `run_pipeline.pbs` via `qsub` and monitor with `qstat -u $USER`.
5. **After completion** (~15 min wallclock), summarise:
   - Counts per condition (Veh / GIP 1h / GIP ON)
   - Any image with `n_mito == 0` or anomalously high LD counts (likely failures)
   - The contents of `$EPHEMERAL/tem_masks/HMAD_Repeat_3/per_condition_summary.csv`
6. **Give me the rsync command** to pull the masks + CSVs back to my Mac.

## Things NOT to do

- Don't change any of the model parameters — they're locked after local tuning.
- Don't try to fix the known veh4-type failures (ER-dense cells) by retraining; flag them, that's a separate later task.
- Don't write new Python — the four scripts work; your job is glue.

## If `setup_envs.sh` fails

Most likely failure: `module load anaconda3/personal` doesn't exist on my account.
Try in order:
  - `module load anaconda3`
  - `module load miniforge`
  - Install miniforge in `$HOME/miniforge3` manually:
    ```
    curl -L -o ~/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash ~/miniforge.sh -b -p $HOME/miniforge3
    source $HOME/miniforge3/etc/profile.d/conda.sh
    conda init bash
    ```

If GPU module is needed: `module load CUDA/12.1` or whatever matches the torch version.
