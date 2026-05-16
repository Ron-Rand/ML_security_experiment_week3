#!/bin/bash
#SBATCH --job-name=adv_attack
#SBATCH --array=0-15
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=23:59:59
#SBATCH --output=/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/logs/%A_%a.out
#SBATCH --error=/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/logs/%A_%a.err

echo "Starting job $SLURM_ARRAY_TASK_ID on $(hostname)"
echo "Time: $(date)"

# activate conda
eval "$(/home/sharifm/teaching/mlsec-0368-3423/ronrand/miniconda3/bin/conda shell.bash hook)"
conda activate mlsec

# run
cd /home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/code
python run_experiment.py $SLURM_ARRAY_TASK_ID

echo "Done: $(date)"
