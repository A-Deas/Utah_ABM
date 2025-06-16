#!/bin/bash
#SBATCH -A MED128              # your project allocation
#SBATCH -J repast_debug        # job name
#SBATCH -p gpu_acmhs           # Section's DGX box, but could use "batch" instead
#SBATCH -N 1                   # 1 node
#SBATCH --gres=gpu:0           # Explicitly request 0 GPUs
#SBATCH --cpus-per-task=1      # Request 1 logical CPUS
#SBATCH -t 0:25:00             # 25 min wall time
#SBATCH -o /ccsopen/home/p5d/Utah_ABM/Logs/debug_output.log  # redirect output log
#SBATCH -e /ccsopen/home/p5d/Utah_ABM/Logs/debug_error.log   # redirect error log
#SBATCH --open-mode=truncate

# Load modules
module purge
module load DefApps gcc/12.2.0 openmpi/4.0.4
source /sw/baseline/miniconda/3.11/anaconda-base/etc/profile.d/conda.sh
conda activate /ccsopen/home/p5d/.conda/envs/utah_abm

# Run your program
srun -n 1 python simulation.py parameters.yaml
