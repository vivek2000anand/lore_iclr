#!/bin/bash
#SBATCH -J PCA-Synthetic-All-OEs-JustIR2-Noisy
#SBATCH -A gts-crozell3-coda20
#SBATCH -t4000
#SBATCH -N1 --gres=gpu:1
#SBATCH -C A100|H100|H200
#SBATCH --mem-per-cpu=32G
#SBATCH -qinferno
#SBATCH --array=0-0
#SBATCH -o out_files/Report-%j.out           
#SBATCH --mail-type=END,FAIL              
#SBATCH --mail-user=vivek2000anand@gmail.com

cd $SLURM_SUBMIT_DIR                            
conda activate effort_dim_env

NUM_PERCEPTS="50"
NUM_TRIPLETS="50000 100"
EMBEDDING_DIMS="3"
INTRINSIC_RANKS="2"
NUM_WORKERS=5
NOISE=0.5
NUM_RUNS=30
SAVE_FOLDER="/storage/home/hcoda1/4/vanand37/r-crozell3-0/vivek/ID_estimation/lore_iclr/results/pca_synthetic/"
FILE_NAME="midnoisy_pca_results_small_3"
CHECKPOINT_SIZE=100
GAMMA=1.
ETA=0.3
JOBID=$SLURM_ARRAY_TASK_ID
NUM_JOBS=$SLURM_ARRAY_TASK_COUNT


echo $FILE_NAME $JOBID / $NUM_JOBS : NUM_PERCEPTS $NUM_PERCEPTS NUM_TRIPLETS $NUM_TRIPLETS EMBEDDING_DIMS $EMBEDDING_DIMS INTRINSIC_RANKS $INTRINSIC_RANKS
srun python /storage/home/hcoda1/4/vanand37/r-crozell3-0/vivek/ID_estimation/lore_iclr/pca_synthetic.py --NUM_PERCEPTS $NUM_PERCEPTS --NUM_TRIPLETS $NUM_TRIPLETS --EMBEDDING_DIMS $EMBEDDING_DIMS --INTRINSIC_RANKS $INTRINSIC_RANKS --NUM_WORKERS $NUM_WORKERS --SAVE_FOLDER $SAVE_FOLDER --FILE_NAME $FILE_NAME --CHECKPOINT_SIZE $CHECKPOINT_SIZE --NUM_JOBS $NUM_JOBS --JOBID $JOBID --NUM_RUNS $NUM_RUNS --NOISE $NOISE --GAMMA $GAMMA --ETA $ETA