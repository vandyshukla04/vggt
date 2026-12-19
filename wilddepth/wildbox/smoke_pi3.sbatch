#!/bin/bash
# Smoke test: pi3 poses on ONE 200-frame WildBox segment.   sbatch smoke_pi3.sbatch
#SBATCH --job-name=wb-smoke-pi3
#SBATCH --partition=gpu-A40
#SBATCH --gres=shard:8
#SBATCH --mem=32768
#SBATCH --time=00:30:00
#SBATCH --output=smoke_pi3_%j.out
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /storage2/3DOM/vshukla/envs/geo || { echo "conda activate failed"; exit 1; }
export HF_HOME=/storage2/3DOM/vshukla/hf_cache
cd /storage2/3DOM/vshukla/repos/vggt/wilddepth/wildbox
echo "job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES node=$(hostname) python=$(which python)"
python -u run_poses.py --method pi3 --repo /storage2/3DOM/vshukla/repos/Pi3 \
    --manifest manifest.json --index index.json --out_dir /storage2/3DOM/vshukla/data/WildBox_poses \
    --only DJI_20230607092838_0003_V/seg3 --keep_depth DJI_20230607092838_0003_V/seg3
