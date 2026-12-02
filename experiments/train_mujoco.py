"""Train an MLP to regress expert actions from states on a MuJoCo dataset (behaviour cloning).

Train MSE, test MSE and NRC1 are written to `<checkpoint folder>/log.csv` every `--log_every`
epochs, and the final model is saved where experiments/eval_mujoco.py looks for it.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nrc.models import MLP  # noqa: E402
from nrc.mujoco import (BATCH_SIZE, ENVS, TRAIN_EPOCHS, checkpoint_path, load_split,  # noqa: E402
                          paper_test_size, regression_metrics)

# Full float32 precision on every GPU and PyTorch version (older versions default to TF32).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=ENVS)
    p.add_argument("--data_size", type=int, required=True, help="number of training samples (paper: 1000 or 20000)")
    p.add_argument("--arch", default="3-256-R", help="<depth>-<width>-R")
    p.add_argument("--wd", type=float, default=0.0, help="weight decay")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=None, help="default: 300,000 for 20K samples, 5,000,000 for 1K")
    p.add_argument("--batch_size", type=int, default=None, help="default: 4096 for 20K samples, 1000 for 1K")
    p.add_argument("--log_every", type=int, default=None, help="epochs between log rows (default: 100 rows in total)")
    p.add_argument("--save_every", type=int, default=None, help="also save a checkpoint every this many epochs")
    p.add_argument("--model_dir", default="./checkpoints")
    p.add_argument("--data_dir", default="./data/mujoco")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.data_size not in TRAIN_EPOCHS and (args.epochs is None or args.batch_size is None):
        p.error("--epochs and --batch_size are required for data sizes other than 1000 and 20000")
    epochs = args.epochs or TRAIN_EPOCHS[args.data_size]
    batch_size = args.batch_size or BATCH_SIZE[args.data_size]
    log_every = args.log_every or max(1, epochs // 100)

    train = load_split(args.data_dir, args.env, "train", args.data_size, args.device)
    test = load_split(args.data_dir, args.env, "test", paper_test_size(args.env, args.data_size), args.device)
    x, y = train
    n = x.shape[0]

    torch.manual_seed(args.seed)
    model = MLP(x.shape[1], y.shape[1], args.arch).to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.wd)

    final_path = checkpoint_path(args.model_dir, args.env, args.data_size, args.arch, args.wd, epochs)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    def save(epoch):
        path = final_path.with_name(final_path.name.replace(f"_ep{epochs}.pt", f"_ep{epoch}.pt"))
        torch.save({"model_state": model.state_dict(), "config": {**vars(args), "epochs": epochs,
                                                                 "batch_size": batch_size}}, path)

    start = time.time()
    with open(final_path.parent / "log.csv", "w", newline="") as f:
        log = csv.DictWriter(f, fieldnames=["epoch", "train_mse", "test_mse", "nrc1"])
        log.writeheader()
        log.writerow({"epoch": 0, **regression_metrics(model, train, test)})
        for epoch in range(1, epochs + 1):
            order = torch.randperm(n, device=args.device)
            for i in range(0, n, batch_size):
                batch = order[i:i + batch_size]
                loss = 0.5 * F.mse_loss(model(x[batch]), y[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch % log_every == 0 or epoch == epochs:
                row = {"epoch": epoch, **regression_metrics(model, train, test)}
                log.writerow(row)
                f.flush()
                print(f"epoch {epoch}/{epochs}  train_mse {row['train_mse']:.4f}  test_mse {row['test_mse']:.4f}  "
                      f"nrc1 {row['nrc1']:.4f}  ({time.time() - start:.0f}s)", flush=True)
            if args.save_every and epoch % args.save_every == 0 and epoch != epochs:
                save(epoch)
    save(epochs)
    print(f"saved {final_path}")


if __name__ == "__main__":
    main()
