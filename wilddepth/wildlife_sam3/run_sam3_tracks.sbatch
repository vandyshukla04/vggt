#!/bin/bash
# SAM 3 detection + tracking on the WildLIFT tracking sequences. Resumable.
#   sbatch run_sam3_tracks.sbatch                      (A40)
#   sbatch -p <other partition> run_sam3_tracks.sbatch (e.g. the L40 partition)
#SBATCH --job-name=wl-sam3
#SBATCH --partition=gpu-A40
#SBATCH --gres=shard:4
#SBATCH --mem=32768
#SBATCH --time=02:00:00
#SBATCH --output=sam3_tracks_%j.out
# 4 shards = 16 GB. Measured on WildDepth (96 frames at 1080p): 6.6 to 13.2 GB, about 34 s per clip.
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /storage3/3DOM/vshukla/envs/sam3 || { echo "conda activate failed"; exit 1; }
cd /storage2/3DOM/vshukla/repos/vggt/wilddepth/wildlife_sam3
echo "job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES node=$(hostname) python=$(which python)"
CKPT=/storage2/3DOM/vshukla/hf_cache_home/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt
python -u run_sam3_tracks.py --bundle /storage2/3DOM/vshukla/data/wildlife27_bundle \
    --out_dir /storage2/3DOM/vshukla/data/wildlife27_sam3 --sam3_repo /storage3/3DOM/vshukla/sam3 --ckpt "$CKPT" "$@"
