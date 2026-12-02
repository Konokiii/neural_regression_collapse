#!/bin/bash
#SBATCH --job-name=nrc_cheetah_run
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --output=%x_%j.out

# Weight-decay sweep of the pixel policy on Cheetah-run: a few training processes at a time on
# one GPU, followed by the evaluation (with simulator rollouts) of every trained model. Needs the
# data written by experiments/prepare_vd4rl.py. Submit from the repository root:
#
#     sbatch launchers/train_vd4rl_sweep.sh
#
# Trained alone on a V100, a 20K-sample model takes about 1.3 h.

DATA_SIZE=20000          # 20000 or 80000 in the paper
WIDTH=256                # hidden width of the policy head
WEIGHT_DECAYS="0 1e-4 5e-4 1e-3 5e-3 1e-2"
PARALLEL=3               # training processes sharing the GPU

# Other settings default to the paper's values and can be passed to train_vd4rl.py, e.g.
#   --lr 3e-4 --batch_size 256 --steps 200000 --seed 0
mkdir -p logs
running=0
for wd in $WEIGHT_DECAYS; do
  python experiments/train_vd4rl.py --data_size $DATA_SIZE --width $WIDTH --wd $wd \
      > logs/cheetah_run_DS${DATA_SIZE}_W${WIDTH}_wd${wd}.log 2>&1 &
  running=$((running + 1))
  if [ $running -ge $PARALLEL ]; then wait; running=0; fi
done
wait

python experiments/eval_vd4rl.py --data_size $DATA_SIZE --width $WIDTH --wd $WEIGHT_DECAYS --n_episodes 100 \
    --out results/cheetah_run_DS${DATA_SIZE}.csv
