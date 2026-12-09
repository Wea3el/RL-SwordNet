#!/bin/bash
#SBATCH --job-name=a2_unit
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/a2_a1env_smoke/unit_%j.out
cd "${SLURM_SUBMIT_DIR}"
/scratch/wz2445/venvs/swordnet/bin/python -m unittest tests.test_a2_env tests.test_a2_match tests.test_a2_command_contract 2>&1 | tail -8
