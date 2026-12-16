"""Run the probe controller, or a DQN checkpoint with --checkpoint, on one example path.

The example paths in data/representative_replays are illustrations, not test data.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from antenna_tracking.controllers import MatchedRecoveryProbeController, SignalFloorRecoveryController
from antenna_tracking.simulation import evaluate_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_path = sorted((Path(__file__).resolve().parents[1] / 'data' / 'representative_replays').glob('*.npz'))
    parser.add_argument('--trajectory', type=Path, default=default_path[0] if default_path else None)
    parser.add_argument('--reset-seed', type=int, default=7)
    parser.add_argument('--checkpoint', type=Path, help='Optional trusted local SB3 DQN checkpoint; no weights are bundled.')
    args = parser.parse_args()
    if args.trajectory is None:
        parser.error('Provide a 9001-by-3 XYZ trajectory NPZ.')
    with np.load(args.trajectory, allow_pickle=False) as payload:
        trajectory_xyz_m = payload['xyz']
    controller = MatchedRecoveryProbeController()
    if args.checkpoint is not None:
        from stable_baselines3 import DQN
        model = DQN.load(str(args.checkpoint), device='cpu')
        if model.observation_space.shape != (28,) or model.action_space.n != 25:
            raise ValueError('Checkpoint must use the 28-feature / 25-action interface')
        controller = SignalFloorRecoveryController(model)
    print(json.dumps({'trajectory': str(args.trajectory), 'reset_seed': args.reset_seed,
                      'metrics': evaluate_trajectory(trajectory_xyz_m, controller, args.reset_seed)}, indent=2))

if __name__ == '__main__':
    main()
