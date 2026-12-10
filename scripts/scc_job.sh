#!/bin/bash -l
# BU Shared Computing Cluster batch job. Submit with:  qsub scripts/scc_job.sh
# Replace YOUR_PROJECT with an SCC project you can charge to (ask your advisor/lab if unsure).
#$ -P YOUR_PROJECT
#$ -N clinical-posttrain
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0          # Ampere or newer, for bfloat16
#$ -l gpu_memory=40G
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log

module load python3/3.12.4   # check `module avail python3` for the current version
source ~/venvs/cpt/bin/activate   # created once with: python -m venv ~/venvs/cpt && pip install -e .
export HF_HOME=/projectnb/YOUR_PROJECT/$USER/hf_cache   # keep model downloads out of your home quota

cd "$SGE_O_WORKDIR"
mkdir -p logs
bash scripts/run_pipeline.sh Qwen/Qwen2.5-1.5B-Instruct
