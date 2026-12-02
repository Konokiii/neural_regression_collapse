#!/bin/bash
#SBATCH --job-name=nrc_mujoco
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32GB
#SBATCH --output=%x_%j.out

# Weight-decay sweep on one MuJoCo dataset: one training process per weight decay, all on the
# same GPU, followed by the evaluation of every trained model. Submit from the repository root:
#
#     sbatch launchers/train_mujoco_sweep.sh
#
# The models are small, so many of them fit on one GPU; they share its speed. Trained alone on a
# V100, a 20K-sample model takes about 0.5 h and a 1K-sample model about 1.7 h.

ENV=halfcheetah          # reacher | swimmer | hopper | halfcheetah | ant
DATA_SIZE=20000          # 20000 or 1000 in the paper
ARCH=3-256-R             # <hidden layers>-<width>-R
WEIGHT_DECAYS="0 1e-5 1e-4 3e-4 5e-4 7e-4 1e-3 3e-3 5e-3 7e-3 1e-2"

# Other settings default to the paper's values and can be passed to train_mujoco.py, e.g.
#   --lr 1e-2 --epochs 300000 --batch_size 4096 --seed 0
mkdir -p logs
for wd in $WEIGHT_DECAYS; do
  python experiments/train_mujoco.py --env $ENV --data_size $DATA_SIZE --arch $ARCH --wd $wd \
      > logs/${ENV}_DS${DATA_SIZE}_${ARCH}_wd${wd}.log 2>&1 &
done
wait

python experiments/eval_mujoco.py --env $ENV --data_size $DATA_SIZE --arch $ARCH --wd $WEIGHT_DECAYS \
    --out results/${ENV}_DS${DATA_SIZE}.csv
