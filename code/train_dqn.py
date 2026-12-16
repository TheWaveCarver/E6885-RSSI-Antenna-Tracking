"""Train one DQN stage with the settings reported in the paper.

Stages, each continuing from the model of the previous stage (--parent):
  rssi        600,000 decisions with the smooth RSSI reward, from scratch
  alignment   1,500,000 decisions with the alignment reward
  targeted    100,000 decisions at learning rate 1e-5; half of the episodes are
              gliders or balloons (the revised universal policy)
  specialist  up to 100,000 decisions for one category at --learning-rate, with an
              optional --mix share of episodes from all categories; checkpoints are
              saved at 10k, 25k, 50k and 100k decisions for selection on validation paths

The reported models were trained by the archived original scripts
(archive/original_experiment_scripts.zip, workflows train_original_models,
targeted_universal_training and train_final_specialists). This script uses the same
network, hyperparameters, rewards and schedules in a readable form.

Training paths are listed in a CSV with columns path,category; each path is an .npz
file holding a 9001-by-3 'xyz' array (0.1 s samples over 900 s, metres, east/north/up
relative to the antenna). Requires requirements-training.txt.

Example:
  python code/train_dqn.py --catalog train.csv --stage rssi --seed 7 --output models/rssi_7.zip
  python code/train_dqn.py --catalog train.csv --stage alignment --seed 7 \\
      --parent models/rssi_7.zip --output models/alignment_7.zip
"""
from pathlib import Path
import argparse
import csv
from collections import defaultdict

# Base DQN settings (Stable-Baselines3 names).
DQN_SETTINGS = dict(learning_rate=1e-4, buffer_size=30_000, learning_starts=1_000, batch_size=64,
                    gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=1_000,
                    exploration_fraction=0.30, exploration_initial_eps=1.0, exploration_final_eps=0.05,
                    max_grad_norm=10.0)
NETWORK = dict(net_arch=[128, 128])
FOCUS_CATEGORIES = ('Glider', 'Hot Air Balloon')
# steps, reward, learning rate (None keeps the parent's), epsilon (start, end, fraction) or None
STAGES = {
    'rssi': dict(steps=600_000, reward='rssi', learning_rate=None, epsilon=None),
    'alignment': dict(steps=1_500_000, reward='alignment', learning_rate=None, epsilon=None),
    'targeted': dict(steps=100_000, reward='alignment', learning_rate=1e-5, epsilon=(0.30, 0.05, 0.20)),
    'specialist': dict(steps=100_000, reward='alignment', learning_rate=None, epsilon=(0.30, 0.05, 0.60)),
}
SPECIALIST_CHECKPOINTS = (10_000, 25_000, 50_000, 100_000)


def read_catalog(catalog_path):
    catalog_path = Path(catalog_path)
    paths = defaultdict(list)
    with catalog_path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            path = Path(row['path'])
            paths[row['category']].append(path if path.is_absolute() else catalog_path.parent / path)
    if not paths:
        raise ValueError(f'No training paths in {catalog_path}')
    return dict(paths)


def build_model(args, stage, env):
    from stable_baselines3 import DQN
    from stable_baselines3.common.utils import get_linear_fn
    if args.stage == 'rssi':
        return DQN('MlpPolicy', env, seed=args.seed, device='cpu', policy_kwargs=NETWORK, verbose=0, **DQN_SETTINGS)
    if args.parent is None:
        raise SystemExit(f'--parent is required for the {args.stage} stage')
    learning_rate = args.learning_rate or stage['learning_rate']
    custom = {'learning_rate': learning_rate} if learning_rate else None
    # Loading starts with an empty replay buffer; the network and optimizer state are kept.
    model = DQN.load(str(args.parent), env=env, device='cpu', force_reset=True, custom_objects=custom)
    if stage['epsilon'] is not None:
        start, end, fraction = stage['epsilon']
        model.exploration_initial_eps, model.exploration_final_eps, model.exploration_fraction = start, end, fraction
        model.exploration_schedule = get_linear_fn(start, end, fraction)
    model.exploration_rate = model.exploration_initial_eps
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--catalog', type=Path, required=True, help='CSV with columns path,category')
    parser.add_argument('--stage', choices=sorted(STAGES), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--parent', type=Path, help='Model from the previous stage')
    parser.add_argument('--output', type=Path, required=True, help='Where to save the final model (.zip)')
    parser.add_argument('--category', help='Target category for the specialist stage')
    parser.add_argument('--learning-rate', type=float, help='Specialist learning rate (1e-5 or 3e-5 in the report)')
    parser.add_argument('--mix', type=float, default=0.0, help='Specialist share of episodes drawn from all categories (0 or 0.2)')
    parser.add_argument('--steps', type=int, help='Override the stage length in decisions')
    args = parser.parse_args()

    from stable_baselines3.common.callbacks import BaseCallback
    from antenna_tracking.environment import AntennaTrackingEnv

    stage = STAGES[args.stage]
    if args.stage == 'specialist' and (args.category is None or args.learning_rate is None):
        parser.error('--category and --learning-rate are required for the specialist stage')
    env_options = dict(reward=stage['reward'])
    if args.stage == 'targeted':
        env_options.update(focus_categories=FOCUS_CATEGORIES, focus_probability=0.5)
    if args.stage == 'specialist':
        env_options.update(category=args.category, specialist_mix=args.mix)
    env = AntennaTrackingEnv(read_catalog(args.catalog), **env_options)
    env.reset(seed=args.seed)
    model = build_model(args, stage, env)
    if model.action_space.n != 25 or model.observation_space.shape != (28,):
        raise ValueError('Model must use the 28-feature / 25-action interface')

    steps = args.steps or stage['steps']
    checkpoints = [n for n in SPECIALIST_CHECKPOINTS if n < steps] if args.stage == 'specialist' else []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    class SaveCheckpoints(BaseCallback):
        def _on_step(self):
            if self.num_timesteps in checkpoints:
                self.model.save(str(args.output.with_name(f'{args.output.stem}_{self.num_timesteps // 1000}k.zip')))
            return True

    model.learn(total_timesteps=steps, reset_num_timesteps=True, callback=SaveCheckpoints(), progress_bar=False)
    model.save(str(args.output))
    print(f'Saved {args.output} after {steps:,} decisions')


if __name__ == '__main__':
    main()
