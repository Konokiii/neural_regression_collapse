"""Evaluate trained MuJoCo regression models: train/test MSE, NRC1 and 2-NN intrinsic dimensions.

For every (architecture, weight decay) pair the final checkpoint is loaded and one CSV row is
written with the columns used in the paper:

    test_mse, train_mse   squared error summed over target dimensions, averaged over samples
    nrc1                  NRC1 of the last-layer features on the training set
    id_x, id_y            2-NN intrinsic dimension of the training inputs / targets
    id_h, id_p            2-NN intrinsic dimension of the last-layer features / predictions

With `--estimators mle phd` the same four intrinsic dimensions are also estimated with the MLE
(Levina & Bickel, 2004) and PHD (Birdal et al., 2021) estimators, in columns id_*_mle and
id_*_phd.
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nrc.metrics import mle_id, phd_id, twonn_id  # noqa: E402
from nrc.models import MLP  # noqa: E402
from nrc.mujoco import (ENVS, TRAIN_EPOCHS, checkpoint_path, load_split, paper_test_size,  # noqa: E402
                          regression_metrics)

PAPER_WEIGHT_DECAYS = [0, 1e-5, 1e-4, 3e-4, 5e-4, 7e-4, 1e-3, 3e-3, 5e-3, 7e-3, 1e-2]
METRICS = ["test_mse", "train_mse", "id_x", "id_h", "id_p", "id_y", "nrc1"]


def intrinsic_dimensions(name, subsamples, full, args):
    """ID columns for one point cloud."""
    def mean(values):
        return round(sum(values) / len(values), 3)

    out = {f"id_{name}": mean([twonn_id(c, args.id_discard_frac, batch_size=args.id_batch_size,
                                        dtype=args.id_dtype) for c in subsamples])}
    if "mle" in args.estimators:
        out[f"id_{name}_mle"] = mean([mle_id(c, dtype=args.id_dtype) for c in subsamples])
    if "phd" in args.estimators:
        out[f"id_{name}_phd"] = round(phd_id(full, seed=args.seed, dtype=args.id_dtype), 3)
    return out


@torch.no_grad()
def evaluate(model, train, test, subsamples, args):
    row = regression_metrics(model, train, test, args.batch_size)
    x_train = train[0]
    features = [model.get_feature(x_train[idx]) for idx in subsamples]
    all_features = model.get_feature(x_train)
    row.update(intrinsic_dimensions("h", features, all_features, args))
    row.update(intrinsic_dimensions("p", [model.project(h) for h in features], model.project(all_features), args))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=ENVS)
    p.add_argument("--data_size", type=int, required=True)
    p.add_argument("--epochs", type=int, default=None, help="epochs the models were trained for (default: as in the paper)")
    p.add_argument("--arch", nargs="+", default=["3-256-R"], help="<depth>-<width>-R")
    p.add_argument("--wd", type=float, nargs="+", default=PAPER_WEIGHT_DECAYS)
    p.add_argument("--reference", help="CSV with arch and wd columns; evaluate exactly those models and report the difference")
    p.add_argument("--model_dir", default="./checkpoints")
    p.add_argument("--data_dir", default="./data/mujoco")
    p.add_argument("--out", required=True)
    p.add_argument("--test_size", type=int, default=None, help="default: as in the paper")
    p.add_argument("--batch_size", type=int, default=8192)
    p.add_argument("--id_n_subsample", type=int, default=10)
    p.add_argument("--id_subsample_frac", type=float, default=0.9)
    p.add_argument("--id_discard_frac", type=float, default=0.2)
    p.add_argument("--id_batch_size", type=int, default=2000)
    p.add_argument("--id_dtype", default="float64", choices=["float64", "float32"])
    p.add_argument("--estimators", nargs="*", default=[], choices=["mle", "phd"],
                   help="estimators to run in addition to 2-NN")
    p.add_argument("--tf32", action="store_true",
                   help="allow TF32 matmul on Ampere or newer GPUs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    id_dtype_name, args.id_dtype = args.id_dtype, getattr(torch, args.id_dtype)
    # PyTorch < 1.12 enables TF32 by default, which perturbs features and distances enough to
    # change the intrinsic dimension of collapsed models. Use full precision unless asked.
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32

    if args.epochs is None and args.data_size not in TRAIN_EPOCHS:
        p.error("--epochs is required for data sizes other than 1000 and 20000")
    epochs = args.epochs or TRAIN_EPOCHS[args.data_size]

    reference = pd.read_csv(args.reference) if args.reference else None
    if reference is not None:
        configs = list(zip(reference.arch, reference.wd))
    else:
        configs = [(arch, wd) for arch in args.arch for wd in args.wd]

    train = load_split(args.data_dir, args.env, "train", args.data_size, args.device)
    test_size = args.test_size or paper_test_size(args.env, args.data_size)
    test = load_split(args.data_dir, args.env, "test", test_size, args.device)

    # Subsamples of the training set for the ID estimates. The inputs/targets and the features
    # use two different sets of subsamples; the same sets are used for every model.
    n_train = train[0].shape[0]
    sub_size = int(args.id_subsample_frac * n_train)
    rng = random.Random(args.seed)
    data_subsamples = [rng.sample(range(n_train), sub_size) for _ in range(args.id_n_subsample)]
    feature_subsamples = [rng.sample(range(n_train), sub_size) for _ in range(args.id_n_subsample)]
    data_ids = intrinsic_dimensions("x", [train[0][idx] for idx in data_subsamples], train[0], args)
    data_ids.update(intrinsic_dimensions("y", [train[1][idx] for idx in data_subsamples], train[1], args))
    print(f"{args.env}-{args.data_size}: {data_ids}, {test[0].shape[0]} test samples")

    rows = []
    for arch, wd in configs:
        path = checkpoint_path(args.model_dir, args.env, args.data_size, arch, wd, epochs)
        model = MLP(train[0].shape[1], train[1].shape[1], arch).to(args.device)
        model.load_state_dict(torch.load(path, map_location=args.device)["model_state"])
        model.eval()
        depth, width, _ = arch.split("-")
        row = {"arch": arch, "wd": wd, "depth": int(depth), "width": int(width),
               "id_subsample_size": sub_size, "id_n_subsample": args.id_n_subsample,
               "id_discard_frac": args.id_discard_frac, "id_dtype": id_dtype_name,
               "max_epochs": epochs, "train_datasize": n_train,
               "test_datasize": test[0].shape[0], **data_ids}
        row.update(evaluate(model, train, test, feature_subsamples, args))
        rows.append(row)
        print(f"  {arch:>9} wd={wd:<7g} test_mse={row['test_mse']:.4f} nrc1={row['nrc1']:.4f} "
              f"id_h={row['id_h']:.3f} id_p={row['id_p']:.3f}", flush=True)

    results = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(f"wrote {args.out}")

    if reference is not None:
        diff = (results[METRICS] - reference[METRICS]).abs()
        print(f"\nabsolute difference to {args.reference}")
        print(pd.DataFrame({"max": diff.max(), "mean": diff.mean()}).to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
