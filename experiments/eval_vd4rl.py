"""Evaluate trained Cheetah-run (V-D4RL) policies: MSE, NRC1, intrinsic dimensions, return.

For every (width, weight decay) pair the latest checkpoint is loaded and one CSV row is written:

    test_mse, train_mse   squared error summed over action dimensions, averaged over samples
    nrc1                  NRC1 of the last-layer features
    id_x, id_y            2-NN intrinsic dimension of the stacked frames / target actions
    id_h, id_p            2-NN intrinsic dimension of the last-layer features / predictions
    rl_score              return in the simulator divided by 10 (only with --n_episodes > 0)

All quantities except rl_score are averaged over `--id_n_subsample` random subsamples of the
training (and, for test_mse, test) set, and need the dataset (see experiments/prepare_vd4rl.py).
`--rollout_only` skips them and only runs the policy in the simulator, which needs no data.

With `--estimators mle phd` the four intrinsic dimensions are also estimated with the MLE
(Levina & Bickel, 2004) and PHD (Birdal et al., 2021) estimators, in columns id_*_mle and
id_*_phd.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nrc.metrics import mle_id, nrc1, phd_id, twonn_id  # noqa: E402
from nrc.models import ConvEncoder, VisualPolicy  # noqa: E402
from nrc.vd4rl import PixelControlEnv, PixelRegressionData, rollout, run_dir  # noqa: E402

PAPER_WEIGHT_DECAYS = [0, 1e-5, 3e-5, 5e-5, 7e-5, 1e-4, 3e-4, 5e-4, 7e-4, 1e-3, 3e-3, 5e-3, 7e-3, 1e-2, 5e-2, 1e-1]
METRICS = ["test_mse", "train_mse", "id_x", "id_h", "id_p", "id_y", "nrc1"]


def load_policy(folder, width, device):
    """Encoder and policy head from the latest checkpoint in `folder`, and its training step."""
    checkpoints = list(folder.glob("checkpoint_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint in {folder}")

    def step(path):
        return int(re.findall(r"checkpoint_(\d+)\.pt", path.name)[0])

    path = max(checkpoints, key=step)
    state = torch.load(path, map_location=device)
    encoder = ConvEncoder().to(device)
    policy = VisualPolicy(encoder.repr_dim, state["actor"]["W.weight"].shape[0], width).to(device)
    encoder.load_state_dict(state["encoder"])
    policy.load_state_dict(state["actor"])
    return encoder.eval(), policy.eval(), step(path)


@torch.no_grad()
def features_of(encoder, policy, obs, device, batch_size=512):
    out = []
    for i in range(0, len(obs), batch_size):
        batch = torch.from_numpy(obs[i:i + batch_size]).float().to(device)
        out.append(policy.get_feature(encoder(batch)))
    return torch.cat(out)


class DatasetEvaluator:
    """MSE, NRC1 and intrinsic dimensions on random subsamples of the training and test data."""

    def __init__(self, args):
        self.args = args
        self.dtype = getattr(torch, args.id_dtype)
        folder = Path(args.data_dir)
        self.train = PixelRegressionData(folder / f"{args.env}_{args.dataset}_train.npz", args.data_size)
        self.test = PixelRegressionData(folder / f"{args.env}_{args.dataset}_test.npz", args.test_size)
        self.all_obs = None

        # ID of the inputs (flattened stacked frames) and of the targets.
        rng = np.random.RandomState(args.seed)
        stats = {}
        for _ in range(args.id_n_subsample):
            obs, target = self.train.get(rng.choice(len(self.train), size=args.id_subsample_size, replace=False))
            self._estimate("x", stats, self._pixels(obs))
            self._estimate("y", stats, torch.from_numpy(target).to(args.device))
        self.data_ids = {k: self._mean(v) for k, v in stats.items()}
        if "phd" in args.estimators:  # PHD uses the whole training set
            self.all_obs, all_targets = self.train.get(np.arange(len(self.train)))
            self.data_ids["id_x_phd"] = self._phd(self._pixels(self.all_obs))
            self.data_ids["id_y_phd"] = self._phd(torch.from_numpy(all_targets).to(args.device))
        print(f"{args.env}-{args.data_size}: {self.data_ids}, {len(self.train)} train / {len(self.test)} test samples")

    def _pixels(self, obs):
        return torch.from_numpy(obs).float().to(self.args.device).flatten(start_dim=1)

    @staticmethod
    def _mean(values):
        return round(float(np.mean(values)), 3)

    def _phd(self, cloud):
        return round(phd_id(cloud, seed=self.args.seed, dtype=self.dtype), 3)

    def _estimate(self, name, stats, cloud):
        """Append the 2-NN (and MLE) estimate of one subsample to stats."""
        a = self.args
        stats.setdefault(f"id_{name}", []).append(twonn_id(cloud, a.id_discard_frac, batch_size=a.id_batch_size, dtype=self.dtype))
        if "mle" in a.estimators:
            stats.setdefault(f"id_{name}_mle", []).append(mle_id(cloud, dtype=self.dtype))

    @torch.no_grad()
    def __call__(self, encoder, policy):
        a, sub = self.args, self.args.id_subsample_size
        rng = np.random.RandomState(a.seed)  # the same subsamples for every model
        ids, mse = {}, {"train_mse": [], "test_mse": [], "nrc1": []}
        for _ in range(a.id_n_subsample):
            obs, target = self.train.get(rng.choice(len(self.train), size=sub, replace=False))
            obs_test, target_test = self.test.get(rng.choice(len(self.test), size=sub, replace=False))
            h = features_of(encoder, policy, obs, a.device)
            pred = policy.project(h)
            pred_test = policy.project(features_of(encoder, policy, obs_test, a.device))
            self._estimate("h", ids, h)
            self._estimate("p", ids, pred)
            mse["nrc1"].append(nrc1(h, target.shape[1]))
            mse["train_mse"].append(((torch.from_numpy(target).to(a.device) - pred) ** 2).sum().item() / sub)
            mse["test_mse"].append(((torch.from_numpy(target_test).to(a.device) - pred_test) ** 2).sum().item() / sub)
        row = {"id_subsample_size": sub, "id_n_subsample": a.id_n_subsample, "id_discard_frac": a.id_discard_frac,
               "id_dtype": a.id_dtype, "train_datasize": self.train.num_steps, "test_datasize": self.test.num_steps}
        row.update({k: float(np.mean(v)) for k, v in mse.items()})
        row.update(self.data_ids)
        row.update({k: self._mean(v) for k, v in ids.items()})
        if "phd" in a.estimators:
            h = features_of(encoder, policy, self.all_obs, a.device)
            row["id_h_phd"], row["id_p_phd"] = self._phd(h), self._phd(policy.project(h))
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="cheetah_run")
    p.add_argument("--dataset", default="expert")
    p.add_argument("--data_size", type=int, required=True)
    p.add_argument("--steps", type=int, default=None, help="gradient steps the models were trained for (default: 10 x data_size)")
    p.add_argument("--width", type=int, nargs="+", default=[256])
    p.add_argument("--wd", type=float, nargs="+", default=PAPER_WEIGHT_DECAYS)
    p.add_argument("--reference", help="CSV with width and wd columns; evaluate exactly those models and report the difference")
    p.add_argument("--model_dir", default="./checkpoints")
    p.add_argument("--data_dir", default="./data/vd4rl")
    p.add_argument("--out", required=True)
    p.add_argument("--test_size", type=int, default=20000)
    p.add_argument("--n_episodes", type=int, default=0, help="simulator rollouts per model (the paper uses 100)")
    p.add_argument("--rollout_only", action="store_true", help="skip the dataset metrics; only needs the simulator")
    p.add_argument("--id_n_subsample", type=int, default=10)
    p.add_argument("--id_subsample_size", type=int, default=18000)
    p.add_argument("--id_discard_frac", type=float, default=0.2)
    p.add_argument("--id_batch_size", type=int, default=1000)
    p.add_argument("--id_dtype", default="float64", choices=["float64", "float32"])
    p.add_argument("--estimators", nargs="*", default=[], choices=["mle", "phd"],
                   help="estimators to run in addition to 2-NN")
    p.add_argument("--tf32", action="store_true",
                   help="allow TF32 matmul on Ampere or newer GPUs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.rollout_only and args.n_episodes <= 0:
        p.error("--rollout_only needs --n_episodes > 0")
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32

    reference = pd.read_csv(args.reference) if args.reference else None
    if reference is not None:
        configs = list(zip(reference.width, reference.wd))
    else:
        configs = [(width, wd) for width in args.width for wd in args.wd]

    dataset_metrics = None if args.rollout_only else DatasetEvaluator(args)

    rows = []
    for width, wd in configs:
        folder = run_dir(args.model_dir, args.env, args.dataset, args.data_size, int(width), wd, args.steps)
        encoder, policy, step = load_policy(folder, int(width), args.device)
        row = {"depth": 3, "width": int(width), "wd": wd, "opt": "adam", "checkpoint_step": step}
        if dataset_metrics is not None:
            row.update(dataset_metrics(encoder, policy))
        row["rl_score"] = row["rl_score_std"] = float("nan")
        if args.n_episodes > 0:
            scores = rollout(encoder, policy, PixelControlEnv(args.env, seed=args.seed), args.n_episodes, args.device)
            row["rl_score"], row["rl_score_std"] = float(scores.mean()), float(scores.std())
        rows.append(row)
        shown = {k: row[k] for k in ["test_mse", "nrc1", "id_h", "id_p", "rl_score"] if k in row}
        print(f"  width={width} wd={wd:<7g} step={step}  " + "  ".join(f"{k}={v:.3f}" for k, v in shown.items()), flush=True)

    results = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(f"wrote {args.out}")

    if reference is not None and dataset_metrics is not None:
        diff = (results[METRICS] - reference[METRICS]).abs()
        print(f"\nabsolute difference to {args.reference}")
        print(pd.DataFrame({"max": diff.max(), "mean": diff.mean()}).to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
