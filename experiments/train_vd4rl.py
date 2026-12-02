"""Train a pixel policy on a V-D4RL dataset by behaviour cloning.

A CNN encoder and a policy head regress arctanh(action) from three stacked 84x84 frames with a
mean squared error (averaged over samples and action dimensions). Both networks are trained
with Adam, with weight decay passed through the optimizer's `weight_decay` argument, and the
frames are randomly shifted by up to 4 pixels as in DrQ-v2.

The training loss, train/test MSE and NRC1 on fixed subsamples, and optionally the simulator
return are written to `<checkpoint folder>/log.csv` every `--log_every` steps, together with a
checkpoint that experiments/eval_vd4rl.py can read.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nrc.metrics import nrc1  # noqa: E402
from nrc.models import ConvEncoder, VisualPolicy  # noqa: E402
from nrc.vd4rl import PixelControlEnv, PixelRegressionData, rollout, run_dir  # noqa: E402

# Full float32 precision on every GPU and PyTorch version (older versions default to TF32).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def orthogonal_init(module):
    """Initialisation of DrQ-v2: orthogonal weights (ReLU gain for convolutions), zero biases."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        nn.init.orthogonal_(module.weight, nn.init.calculate_gain("relu"))
        nn.init.zeros_(module.bias)


def random_shift(obs, pad=4):
    """Shift every image by a random integer offset in [-pad, pad] pixels, replicating the border."""
    n, _, h, w = obs.shape
    padded = F.pad(obs, (pad,) * 4, mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    line = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=obs.device, dtype=obs.dtype)[:h]
    line = line.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    grid = torch.cat([line, line.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, size=(n, 1, 1, 2), device=obs.device, dtype=obs.dtype)
    return F.grid_sample(padded, grid + shift * 2.0 / (h + 2 * pad), padding_mode="zeros", align_corners=False)


class GpuData:
    """A PixelRegressionData split held on the GPU for fast random batches."""

    def __init__(self, data, device):
        self.frames = torch.from_numpy(data.frames).to(device)                # uint8
        self.frame_index = torch.from_numpy(data.frame_index).to(device)
        self.targets = torch.from_numpy(data.targets).to(device)

    def __len__(self):
        return self.targets.shape[0]

    def get(self, index):
        obs = self.frames[self.frame_index[index]]                            # (n, stack, 3, 84, 84)
        return obs.flatten(1, 2).float(), self.targets[index]


@torch.no_grad()
def regression_metrics(encoder, policy, train, test, train_index, test_index, batch_size=500):
    def predict(data, index):
        feats, targets = [], []
        for i in range(0, len(index), batch_size):
            obs, target = data.get(index[i:i + batch_size])
            feats.append(policy.get_feature(encoder(obs)))
            targets.append(target)
        return torch.cat(feats), torch.cat(targets)

    h, target = predict(train, train_index)
    h_test, target_test = predict(test, test_index)
    return {"train_mse": ((target - policy.project(h)) ** 2).sum().item() / len(target),
            "test_mse": ((target_test - policy.project(h_test)) ** 2).sum().item() / len(target_test),
            "nrc1": nrc1(h, target.shape[1])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="cheetah_run")
    p.add_argument("--dataset", default="expert")
    p.add_argument("--data_size", type=int, required=True, help="number of training steps of data (paper: 20000 or 80000)")
    p.add_argument("--width", type=int, default=256, help="hidden width of the policy head")
    p.add_argument("--wd", type=float, default=0.0, help="weight decay of encoder and policy")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--steps", type=int, default=None, help="gradient steps (default: 10 x data_size)")
    p.add_argument("--log_every", type=int, default=None, help="steps between log rows and checkpoints (default: 20 in total)")
    p.add_argument("--eval_episodes", type=int, default=0, help="simulator rollouts at every log row")
    p.add_argument("--test_size", type=int, default=20000)
    p.add_argument("--model_dir", default="./checkpoints")
    p.add_argument("--data_dir", default="./data/vd4rl")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    steps = args.steps or 10 * args.data_size
    log_every = args.log_every or max(1, steps // 20)

    folder = Path(args.data_dir)
    train = GpuData(PixelRegressionData(folder / f"{args.env}_{args.dataset}_train.npz", args.data_size), args.device)
    test = GpuData(PixelRegressionData(folder / f"{args.env}_{args.dataset}_test.npz", args.test_size), args.device)

    torch.manual_seed(args.seed)
    encoder = ConvEncoder().to(args.device)
    policy = VisualPolicy(encoder.repr_dim, train.targets.shape[1], args.width).to(args.device)
    encoder.apply(orthogonal_init)
    policy.apply(orthogonal_init)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(policy.parameters()),
                                 lr=args.lr, weight_decay=args.wd)

    # Fixed subsamples for the logged metrics.
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    train_index = torch.randperm(len(train), device=args.device, generator=generator)[:5000]
    test_index = torch.randperm(len(test), device=args.device, generator=generator)[:5000]
    env = PixelControlEnv(args.env, seed=args.seed) if args.eval_episodes > 0 else None

    out_dir = run_dir(args.model_dir, args.env, args.dataset, args.data_size, args.width, args.wd, steps)
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(step):
        torch.save({"encoder": encoder.state_dict(), "actor": policy.state_dict(),
                    "config": {**vars(args), "steps": steps}}, out_dir / f"checkpoint_{step}.pt")

    start, losses = time.time(), []
    with open(out_dir / "log.csv", "w", newline="") as f:
        log = csv.DictWriter(f, fieldnames=["step", "loss", "train_mse", "test_mse", "nrc1", "rl_score"])
        log.writeheader()
        for step in range(1, steps + 1):
            index = torch.randperm(len(train), device=args.device)[:args.batch_size]
            obs, target = train.get(index)
            loss = F.mse_loss(policy(encoder(random_shift(obs))), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step % log_every == 0 or step == steps:
                row = {"step": step, "loss": float(np.mean(losses)),
                       **regression_metrics(encoder, policy, train, test, train_index, test_index),
                       "rl_score": rollout(encoder, policy, env, args.eval_episodes, args.device).mean() if env else float("nan")}
                log.writerow(row)
                f.flush()
                losses = []
                save(step)
                print(f"step {step}/{steps}  loss {row['loss']:.4f}  train_mse {row['train_mse']:.3f}  "
                      f"test_mse {row['test_mse']:.3f}  nrc1 {row['nrc1']:.3f}  rl_score {row['rl_score']:.1f}  "
                      f"({time.time() - start:.0f}s)", flush=True)
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
