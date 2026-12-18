#!/bin/bash
# SAM 3 animal masks for every clip list in clips/. Resumable.   sbatch run_sam3.sbatch
#SBATCH --job-name=wd-sam3
#SBATCH --partition=gpu-A40
#SBATCH --gres=shard:4
#SBATCH --mem=32768
#SBATCH --time=12:00:00
#SBATCH --output=sam3_%j.out
# 4 shards = 16 GB of one card (measured for a 96-frame clip with one animal: 6.8 GB used, 7.2 GB reserved;
# more animals need more). About 34 s per clip, 546 clips: about 5 hours.
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /storage3/3DOM/vshukla/envs/sam3 || { echo "conda activate failed"; exit 1; }
cd /storage2/3DOM/vshukla/repos/vggt/wilddepth
echo "job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES node=$(hostname) python=$(which python)"
CKPT=/storage2/3DOM/vshukla/hf_cache_home/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt
ls clips/*.json >/dev/null 2>&1 || { echo "no clip lists in clips/"; exit 1; }
python -u run_sam3_masks.py --clips clips/*.json --sam3_repo /storage3/3DOM/vshukla/sam3 --ckpt "$CKPT"
