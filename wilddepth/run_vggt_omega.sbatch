#!/bin/bash
# VGGT-Omega over every clip list in clips/. Resumable.   sbatch run_vggt_omega.sbatch
#SBATCH --job-name=wd-vggt-omega
#SBATCH --partition=gpu-A40
#SBATCH --gres=shard:8
#SBATCH --mem=32768
#SBATCH --time=12:00:00
#SBATCH --output=vggt_omega_%j.out
# 8 shards = 32 GB of one card (peak not measured yet; adjust after the smoke test).
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /storage2/3DOM/vshukla/envs/geo || { echo "conda activate failed"; exit 1; }
cd /storage2/3DOM/vshukla/repos/vggt/wilddepth
echo "job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES node=$(hostname) python=$(which python)"
ls clips/*.json >/dev/null 2>&1 || { echo "no clip lists in clips/: run fetch_release.sh first"; exit 1; }
python -u run_vggt_omega.py --repo /storage2/3DOM/vshukla/repos/vggt-omega \
    --ckpt /storage2/3DOM/vshukla/checkpoints/vggt_omega/vggt_omega_1b_416_reproduce.pt \
    --clips clips/*.json --preds_dir preds
