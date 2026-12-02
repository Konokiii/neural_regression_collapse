"""V-D4RL pixel datasets as a regression problem, and the matching DeepMind Control environment."""
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch


def run_dir(model_dir, env, dataset, data_size, width, wd, steps=None):
    """Folder holding the checkpoints of one training run."""
    wd = "0" if wd == 0 else str(wd)
    steps = steps or 10 * data_size
    return (Path(model_dir) / env /
            f"E{env}_{dataset}_MaxT{steps}_DS{data_size}_WD{wd}_Depth3_Width{width}_Optadam")


class PixelRegressionData:
    """(stacked frames, action) pairs built from a file written by experiments/prepare_vd4rl.py.

    The input of sample t is the `frame_stack` frames preceding action a_t (the first frame of an
    episode is repeated while fewer are available); the target is arctanh(a_t), the action before
    tanh squashing. The last `n_step - 1` transitions of every episode are left out, which keeps
    the sample set identical to the one drawn by the DrQ-v2 replay buffer used for training.
    """

    def __init__(self, path, size=None, frame_stack=3, n_step=3):
        data = np.load(path)
        self.frames = data["observation"][:size]                      # (T, 3, 84, 84) uint8
        actions = np.clip(data["action"][:size], -1 + 1e-7, 1 - 1e-7)
        is_first = data["step_type"][:size] == 0

        frame_index, action_index = [], []
        starts = np.flatnonzero(is_first)
        for start, end in zip(starts, list(starts[1:]) + [len(is_first)]):
            for t in range(start + 1, end - (n_step - 1)):            # a_t is stored next to frame t
                frame_index.append([max(start, t - k) for k in range(frame_stack, 0, -1)])
                action_index.append(t)
        self.frame_index = np.asarray(frame_index)
        self.targets = np.arctanh(actions)[action_index].astype(np.float32)
        self.num_steps = len(is_first)

    def __len__(self):
        return len(self.targets)

    def get(self, index):
        """Stacked observations (n, 3 * frame_stack, 84, 84) uint8 and targets (n, action_dim)."""
        obs = self.frames[self.frame_index[index]]
        return obs.reshape(len(index), -1, *obs.shape[-2:]), self.targets[index]


class PixelControlEnv:
    """DeepMind Control task with 84x84 pixel observations, action repeat and frame stacking."""

    def __init__(self, name="cheetah_run", seed=0, frame_stack=3, action_repeat=2, size=84):
        os.environ.setdefault("MUJOCO_GL", "egl")
        from dm_control import suite
        domain, task = name.split("_", 1)
        self.env = suite.load(domain, task, task_kwargs={"random": seed}, visualize_reward=False)
        self.frames = deque(maxlen=frame_stack)
        self.action_repeat, self.size = action_repeat, size

    def _observation(self):
        return np.concatenate(self.frames, axis=0)

    def _render(self):
        return self.env.physics.render(height=self.size, width=self.size, camera_id=0).transpose(2, 0, 1).copy()

    def reset(self):
        self.env.reset()
        frame = self._render()
        for _ in range(self.frames.maxlen):
            self.frames.append(frame)
        return self._observation()

    def step(self, action):
        """Returns (observation, reward summed over the repeated action, episode finished)."""
        reward = 0.0
        for _ in range(self.action_repeat):
            time_step = self.env.step(action)
            reward += time_step.reward or 0.0
            if time_step.last():
                break
        self.frames.append(self._render())
        return self._observation(), reward, time_step.last()


@torch.no_grad()
def rollout(encoder, policy, env, n_episodes, device):
    """Run the policy in the simulator; returns the per-episode returns divided by 10 (0-100 scale)."""
    scores = []
    for _ in range(n_episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            action = torch.tanh(policy(encoder(torch.from_numpy(obs[None]).float().to(device))))
            obs, reward, done = env.step(action.cpu().numpy().flatten())
            total += reward
        scores.append(total / 10.0)
    return np.asarray(scores)
