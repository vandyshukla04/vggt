#!/bin/bash
# Smoke test: cut3r poses on ONE 200-frame WildBox segment.   sbatch smoke_cut3r.sbatch
#SBATCH --job-name=wb-smoke-cut3r
#SBATCH --partition=gpu-A40
#SBATCH --gres=shard:4
#SBATCH --mem=32768
#SBATCH --time=00:30:00
#SBATCH --output=smoke_cut3r_%j.out
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /storage2/3DOM/vshukla/envs/cut3r || { echo "conda activate failed"; exit 1; }
export HF_HOME=/storage2/3DOM/vshukla/hf_cache
cd /storage2/3DOM/vshukla/repos/vggt/wilddepth/wildbox
echo "job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES node=$(hostname) python=$(which python)"
python -u run_poses.py --method cut3r --repo /storage2/3DOM/vshukla/repos/CUT3R --ckpt /storage2/3DOM/vshukla/checkpoints/cut3r/cut3r_512_dpt_4_64.pth \
    --manifest manifest.json --index index.json --out_dir /storage2/3DOM/vshukla/data/WildBox_poses \
    --only DJI_20230607092838_0003_V/seg3 --keep_depth DJI_20230607092838_0003_V/seg3
