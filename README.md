# Geometric Analysis of Neural Regression Collapse via Intrinsic Dimension

Official code for [Geometric Analysis of Neural Regression Collapse via Intrinsic Dimension](https://arxiv.org/abs/2510.01105)
(NeurIPS 2026). Under Neural Regression Collapse (NRC), we study the intrinsic dimension of features in regression tasks: behavior
cloning on MuJoCo and V-D4RL locomotion data. This repo also implements NRC1-3 of
[The Prevalence of Neural Collapse in Neural Multivariate Regression](https://arxiv.org/abs/2409.04180)
(NeurIPS 2024).

<p align="center">
  <img src="assets/overview.png" alt="NRC1, NRC2, NRC3 and intrinsic dimension of last-layer features">
</p>

```
├── nrc/
│   ├── metrics.py         intrinsic dimension (2-NN, MLE, PHD) and NRC1-3
│   ├── models.py          MLP and pixel policy
│   ├── mujoco.py          MuJoCo data
│   └── vd4rl.py           V-D4RL data and simulator
├── experiments/
│   ├── train_mujoco.py
│   ├── eval_mujoco.py
│   ├── prepare_vd4rl.py
│   ├── train_vd4rl.py
│   └── eval_vd4rl.py
├── launchers/             SLURM examples for weight-decay sweeps
├── data/mujoco/           MuJoCo samples used in the paper
├── checkpoints/           nine model checkpoints from the paper
└── results/paper/         values plotted in the paper
```

## Installation

The code needs PyTorch, NumPy and pandas. Cheetah-run additionally needs `h5py` (data
preparation) and `dm_control` (simulator rollouts).

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper (Python 3.8, PyTorch 1.10.1); newer
versions work as well.

### A note on numerical precision

The 2-NN estimator depends on nearest-neighbor distances and can therefore be sensitive to
floating-point precision when features lie very close together. Some numbers in the paper were computed on NVIDIA A100 GPUs with PyTorch 1.10, where matrix
multiplication defaults to TF32. This code computes distances in float64 by default. The two agree
closely except for strongly collapsed models on Swimmer-20K and Reacher-20K, where
float64 gives relatively higher ID_H. To recompute the paper's values exactly, run the evaluation scripts with `--id_dtype float32 --tf32` on an
Ampere or newer GPU.

## Data

**MuJoCo.** `data/mujoco/<env>_{train,test}.npz` hold the expert state-action pairs used in the
paper: the first 20,000 training samples of each task (the 1K experiments use the first 1,000 of
them) and the held-out samples used for the test MSE. Each file has an `observations` and an
`actions` array. They are subsets of the D4RL expert datasets ([Fu et al., 2020](https://arxiv.org/abs/2004.07219))
for Hopper, Halfcheetah and Ant, and of the expert data of
[Gallouédec et al. (2024)](https://huggingface.co/datasets/jat-project/jat-dataset) for Reacher and Swimmer.

**Cheetah-run.** The pixel data are too large to ship. Download the 84px `cheetah_run` `expert`
dataset from [V-D4RL](https://github.com/conglu1997/v-d4rl) (Lu et al., 2023) and convert it:

```bash
python experiments/prepare_vd4rl.py --hdf5_dir /path/to/cheetah_run/expert/84px
```

This writes `data/vd4rl/cheetah_run_expert_{train,test}.npz` (160 and 40 episodes).

## Checkpoints

`checkpoints/` contains nine of the paper's models, three per dataset: one that is not collapsed
(ID_H > ID_Y), one with ID_H close to ID_Y, and one that is collapsed (ID_H < ID_Y).

| Dataset | Model | Weight decay |
|---|---|---|
| Halfcheetah-20K | 3x256 MLP | 0, 3e-3, 1e-2 |
| Halfcheetah-1K | 3x256 MLP | 0, 3e-3, 1e-2 |
| Cheetah-run-20K | pixel policy, width 256 | 0, 1e-3, 1e-2 |

```bash
# evaluate the Halfcheetah-20K checkpoints
python experiments/eval_mujoco.py --env halfcheetah --data_size 20000 --wd 0 3e-3 1e-2 \
    --out out/halfcheetah_20k.csv

# returns of the Cheetah-run policies in the simulator; needs no dataset
python experiments/eval_vd4rl.py --data_size 20000 --wd 0 1e-3 1e-2 --rollout_only --n_episodes 100 \
    --out out/cheetah_run_returns.csv
```

## Training

```bash
# 3x256 MLP on Halfcheetah with 20K samples and weight decay 1e-3
python experiments/train_mujoco.py --env halfcheetah --data_size 20000 --arch 3-256-R --wd 1e-3

# pixel policy on Cheetah-run with 20K samples
python experiments/train_vd4rl.py --data_size 20000 --wd 1e-3
```

The paper's settings are the default command-line arguments of each script. Each run writes its
metrics over training to `log.csv` next to its checkpoints, under `checkpoints/`.

`launchers/train_mujoco_sweep.sh` and `launchers/train_vd4rl_sweep.sh` show how to train a whole
weight-decay sweep in parallel on one GPU and evaluate it afterwards.

## Evaluation

Each script loads the final checkpoint of every requested model, computes its metrics with the
functions in `nrc/`, and writes one CSV row per model.

```bash
# a weight-decay sweep of the 3x256 MLP on Halfcheetah with 20K training samples
python experiments/eval_mujoco.py --env halfcheetah --data_size 20000 \
    --arch 3-256-R --wd 0 1e-5 1e-4 1e-3 1e-2 --out out/halfcheetah_20k.csv

# Cheetah-run pixel policies, with 100 simulator rollouts per model
python experiments/eval_vd4rl.py --data_size 20000 --n_episodes 100 \
    --wd 0 1e-3 1e-2 --out out/cheetah_run_20k.csv
```

Adding `--estimators mle phd` also reports the intrinsic dimensions under the MLE
([Levina & Bickel, 2004](https://papers.nips.cc/paper_files/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html))
and PHD ([Birdal et al., 2021](https://arxiv.org/abs/2111.13171)) estimators, in columns `id_*_mle` and `id_*_phd`, as
in the estimator comparison of the paper's appendix.


## Citation

```bibtex
@inproceedings{dong2026geometric,
  title     = {Geometric Analysis of Neural Regression Collapse via Intrinsic Dimension},
  author    = {Dong, Zixuan and Adhikari, Bimarsha and Andriopoulos, George and Ross, Keith W.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}

@inproceedings{andriopoulos2024prevalence,
  title     = {The Prevalence of Neural Collapse in Neural Multivariate Regression},
  author    = {Andriopoulos, George and Dong, Zixuan and Guo, Li and Zhao, Zifan and Ross, Keith W.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}
```
