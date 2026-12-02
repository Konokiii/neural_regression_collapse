"""MuJoCo behaviour-cloning regression: data, the paper's protocol, and model-level metrics."""
from pathlib import Path

import numpy as np
import torch

from .metrics import nrc1

ENVS = ["reacher", "swimmer", "hopper", "halfcheetah", "ant"]

# Training length and batch size used in the paper, by number of training samples.
TRAIN_EPOCHS = {1000: 5_000_000, 20000: 300_000}
BATCH_SIZE = {1000: 1000, 20000: 4096}


def paper_test_size(env, data_size):
    """Number of held-out samples used in the paper (the first ones of the test file)."""
    if data_size == 20000:
        return 4000
    return 1000 if env == "swimmer" else None  # None: the whole test file


def load_split(data_dir, env, split, size, device):
    """First `size` (state, action) pairs of `<data_dir>/<env>_<split>.npz` as float32 tensors."""
    data = np.load(Path(data_dir) / f"{env}_{split}.npz")
    x, y = data["observations"][:size], data["actions"][:size]
    return (torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(y, dtype=torch.float32, device=device))


def checkpoint_path(model_dir, env, data_size, arch, wd, epochs=None):
    epochs = epochs or TRAIN_EPOCHS[data_size]
    wd = "0" if wd == 0 else str(wd)
    name = f"E{env}_MaxEp{epochs}_DS{data_size}_WD{wd}_A{arch}"
    return Path(model_dir) / env / name / f"{name}_ep{epochs}.pt"


@torch.no_grad()
def regression_metrics(model, train, test, batch_size=8192):
    """Train/test MSE and NRC1 of the training features.

    MSE is the squared error summed over target dimensions and averaged over samples. NRC1 is
    computed per batch of the training set and averaged, as in the paper.
    """
    was_training = model.training
    model.eval()
    (x_train, y_train), (x_test, y_test) = train, test
    train_se, nrc1_values = 0.0, []
    for i in range(0, x_train.shape[0], batch_size):
        features = model.get_feature(x_train[i:i + batch_size])
        train_se += ((y_train[i:i + batch_size] - model.project(features)) ** 2).sum().item()
        nrc1_values.append(nrc1(features, y_train.shape[1]))
    test_se = sum(((y_test[i:i + batch_size] - model(x_test[i:i + batch_size])) ** 2).sum().item()
                  for i in range(0, x_test.shape[0], batch_size))
    model.train(was_training)
    return {"train_mse": train_se / x_train.shape[0], "test_mse": test_se / x_test.shape[0],
            "nrc1": sum(nrc1_values) / len(nrc1_values)}
