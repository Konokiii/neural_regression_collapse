"""Turn a V-D4RL dataset into the train/test files used by train_vd4rl.py and eval_vd4rl.py.

Download the 84px `cheetah_run` `expert` data from V-D4RL (https://github.com/conglu1997/v-d4rl)
and point --hdf5_dir at the folder holding its `*.hdf5` files. They are concatenated in file
order; the first 80% of the steps become the training file and the rest the test file (160 and
40 episodes for Cheetah-run expert).
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

KEYS = ["observation", "action", "step_type"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hdf5_dir", required=True)
    p.add_argument("--env", default="cheetah_run")
    p.add_argument("--dataset", default="expert")
    p.add_argument("--out_dir", default="./data/vd4rl")
    p.add_argument("--train_fraction", type=float, default=0.8)
    args = p.parse_args()

    files = sorted(Path(args.hdf5_dir).glob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"no .hdf5 file in {args.hdf5_dir}")
    parts = {k: [] for k in KEYS}
    for file in files:
        with h5py.File(file, "r") as f:
            for k in KEYS:
                parts[k].append(f[k][:])
    data = {k: np.concatenate(v) for k, v in parts.items()}

    n = len(data["action"])
    split = int(n * args.train_fraction)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", slice(0, split)), ("test", slice(split, n))]:
        path = out_dir / f"{args.env}_{args.dataset}_{name}.npz"
        np.savez(path, **{k: v[part] for k, v in data.items()})
        print(f"{path}: {len(data['action'][part])} steps, {int((data['step_type'][part] == 0).sum())} episodes")


if __name__ == "__main__":
    main()
