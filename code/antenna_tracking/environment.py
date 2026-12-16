"""Gymnasium environment used to train the DQN on recorded trajectories.

Each episode draws one training path, starts the antenna within 2 deg azimuth and
1.5 deg elevation of the target, and runs 300 decisions of 3 s. The observation is
the 28-value history from AntennaPlayback; the episode ends by truncation.

Category sampling covers the three training setups in the report:
- universal: categories drawn uniformly;
- targeted: with probability focus_probability draw from focus_categories,
  otherwise uniformly from all categories;
- specialist: the target category, or with probability specialist_mix a uniform draw.
"""
from pathlib import Path
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from .configuration import ACTION_COMMANDS_DEG, DECISIONS_PER_EPISODE
from .rewards import rssi_reward
from .simulation import AntennaPlayback


class AntennaTrackingEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, paths_by_category, reward='alignment', category=None,
                 focus_categories=(), focus_probability=0.0, specialist_mix=0.0):
        super().__init__()
        if reward not in ('alignment', 'rssi'):
            raise ValueError("reward must be 'alignment' or 'rssi'")
        self.paths_by_category = {name: [Path(p) for p in paths] for name, paths in paths_by_category.items() if paths}
        self.categories = sorted(self.paths_by_category)
        for name in ([category] if category else []) + list(focus_categories):
            if name not in self.paths_by_category:
                raise ValueError(f'No training paths for category {name!r}')
        self.reward_kind = reward
        self.category = category
        self.focus_categories = tuple(focus_categories)
        self.focus_probability = float(focus_probability)
        self.specialist_mix = float(specialist_mix)
        self.action_space = spaces.Discrete(len(ACTION_COMMANDS_DEG))
        self.observation_space = spaces.Box(-1.0, 1.0, (28,), dtype=np.float32)
        self.playback = None

    def _draw_category(self):
        rng = self.np_random
        if self.category is not None:
            if self.specialist_mix > 0 and rng.random() < self.specialist_mix:
                return self.categories[int(rng.integers(len(self.categories)))]
            return self.category
        if self.focus_categories and rng.random() < self.focus_probability:
            return self.focus_categories[int(rng.integers(len(self.focus_categories)))]
        return self.categories[int(rng.integers(len(self.categories)))]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        paths = self.paths_by_category[self._draw_category()]
        path = paths[int(self.np_random.integers(len(paths)))]
        with np.load(path, allow_pickle=False) as payload:
            trajectory_xyz_m = payload['xyz']
        self.playback = AntennaPlayback(trajectory_xyz_m)
        observation = self.playback.reset(int(self.np_random.integers(1, 2**31 - 1)))
        return observation, {}

    def step(self, action):
        if self.playback is None:
            raise RuntimeError('Call reset() before step()')
        action = int(action)
        observation, alignment, diagnostics = self.playback.advance(action)
        if self.reward_kind == 'alignment':
            reward = alignment
        else:
            reward = rssi_reward(diagnostics['measured_rssi_dbm'], ACTION_COMMANDS_DEG[action])
        truncated = self.playback.decision_index >= DECISIONS_PER_EPISODE
        return observation, float(reward), False, bool(truncated), {}
