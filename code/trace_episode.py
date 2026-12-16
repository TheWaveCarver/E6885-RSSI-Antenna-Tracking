"""Replay traced development episodes with saved DQN models and plot them.

The 46 paths in data/controller_traces were traced with the classical controller and the
original DQN models. This script rebuilds each traced episode (target position at every
decision and the same sensor seed), checks the rebuild against the recorded classical
trace, then runs saved DQN checkpoints on the same episode and plots them next to the
recorded traces. 45 of the 46 traced paths rebuild exactly. Models are evaluated with
antenna_tracking.numpy_policy, so PyTorch is not needed; --sb3 uses Stable-Baselines3.

Example, with any saved models:
  python code/trace_episode.py --path 2176483661 --path 2182483678 \\
      --checkpoint model_7.zip --checkpoint model_21.zip ... \\
      --label "Revised DQN" --output figures/failure_traces_revised.pdf

The revised-policy traces in the report (data/controller_traces/REVISED_UNIVERSAL_REPLAYS.csv)
are rebuilt with --revised-models, which replays the five revised universal models in
models/revised_universal, checks each model hash against
data/independent_confirmation/EVALUATION_PROTOCOL_LOCK.json, and compares each replay with
the availability recorded in data/full_validation:
  python code/trace_episode.py --revised-models
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from antenna_tracking.controllers import MatchedRecoveryProbeController, SignalFloorRecoveryController
from antenna_tracking.numpy_policy import NumpyDQNPolicy
from antenna_tracking.simulation import AntennaPlayback

ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = ROOT / 'data' / 'controller_traces' / 'paths'
COLORS = {'classical': '#a3a3a3', 'original': '#8a5fb0', 'replayed': '#315a87', 'range': '#48764b'}
FIGURE_PATHS = ('2176483661', '2182483678')
MODEL_SEEDS = (7, 21, 42, 101, 202)


def load_trace(path_seed):
    with np.load(TRACE_DIR / f'{path_seed}.npz', allow_pickle=False) as payload:
        fields = {name: index for index, name in enumerate(payload['fields'])}
        return dict(trace=payload['trace'], fields=fields, families=list(payload['families']),
                    sensor_seed=int(payload['sensor_seed']))


def _xyz(range_m, azimuth_deg, elevation_deg):
    azimuth, elevation = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([range_m * np.cos(elevation) * np.cos(azimuth),
                     range_m * np.cos(elevation) * np.sin(azimuth),
                     range_m * np.sin(elevation)])


def rebuild_trajectory(recorded):
    """9001-by-3 path whose decision-point samples equal the recorded target positions."""
    trace, field = recorded['trace'][0], recorded['fields']
    points = np.zeros((301, 3))
    points[0] = _xyz(trace[0, field['range_m']], trace[0, field['target_az_before']], trace[0, field['target_el_before']])
    for step in range(300):
        points[step + 1] = _xyz(trace[step, field['range_m']], trace[step, field['target_az_after']], trace[step, field['target_el_after']])
    trajectory = np.zeros((9001, 3))
    for axis in range(3):
        trajectory[:, axis] = np.interp(np.arange(9001), np.arange(0, 9001, 30), points[:, axis])
    return trajectory


def replay(trajectory, controller, sensor_seed):
    """Pointing error and clipped measured RSSI after each of the 300 decisions."""
    playback = AntennaPlayback(trajectory)
    observation = playback.reset(sensor_seed)
    errors, powers = [], []
    for _ in range(300):
        observation, _, diagnostics = playback.advance(controller.act(observation))
        errors.append(diagnostics['pointing_error_deg'])
        powers.append(float(np.clip(diagnostics['measured_rssi_dbm'], -110.0, -60.0)))
    return np.array(errors), np.array(powers)


def check_rebuild(recorded, trajectory):
    field = recorded['fields']
    expected = recorded['trace'][recorded['families'].index('Probe25_recovery'), :, field['error_after']]
    errors, _ = replay(trajectory, MatchedRecoveryProbeController(), recorded['sensor_seed'])
    mismatch = float(np.abs(errors - expected).max())
    if mismatch > 1e-3:
        # Traced positions are stored in single precision, so a near-tie can occasionally flip a
        # decision (1 of the 46 traced paths); the plot is then an approximate replay.
        print(f'Warning: rebuilt episode differs from the recorded classical trace by up to {mismatch:.3f} deg')
    return mismatch


def load_model(path, use_sb3=False):
    if use_sb3:
        from stable_baselines3 import DQN
        model = DQN.load(str(path), device='cpu')
    else:
        model = NumpyDQNPolicy.load(path)
    if model.observation_space.shape != (28,) or model.action_space.n != 25:
        raise ValueError(f'{path} does not use the 28-feature / 25-action interface')
    return model


def rebuild_revised_replays(model_folder):
    """Write data/controller_traces/REVISED_UNIVERSAL_REPLAYS.csv (and a .json summary)."""
    import pandas as pd
    lock = json.loads((ROOT / 'data/independent_confirmation/EVALUATION_PROTOCOL_LOCK.json').read_text())['models']
    recorded_episodes = pd.read_csv(ROOT / 'data/full_validation/REVISED_VALIDATION_EPISODES.csv')
    rows, summary = [], []
    for path_seed in FIGURE_PATHS:
        recorded = load_trace(path_seed)
        trajectory = rebuild_trajectory(recorded)
        check_rebuild(recorded, trajectory)
        for model_seed in MODEL_SEEDS:
            model_path = Path(model_folder) / f'seed_{model_seed}.zip'
            if not model_path.exists():  # layout of the original training output
                model_path = Path(model_folder) / f'aerial50_lr1e5__{model_seed}' / 'checkpoint_100000.zip'
            model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if model_hash != lock[f'targeted_parent__{model_seed}']['model_sha256']:
                raise ValueError(f'{model_path} is not the locked revised universal model for seed {model_seed}')
            errors, powers = replay(trajectory, SignalFloorRecoveryController(load_model(model_path)), recorded['sensor_seed'])
            match = recorded_episodes[(recorded_episodes.seed == int(path_seed)) & (recorded_episodes.model_seed == model_seed)
                                      & (recorded_episodes.family == 'RevisedUniversal_recovery')]
            recorded_value = float(match.within_3deg_pct.iloc[0])
            replayed_value = float(100 * np.mean(errors <= 3))
            matches = bool(abs(replayed_value - recorded_value) < 0.05)
            summary.append(dict(path_seed=int(path_seed), model_seed=model_seed, model_sha256=model_hash,
                                replayed_within_3deg_pct=round(replayed_value, 4), recorded_within_3deg_pct=recorded_value,
                                matches_recorded=matches))
            rows += [dict(path_seed=int(path_seed), model_seed=model_seed, decision=k + 1, pointing_error_deg=round(float(e), 6),
                          measured_rssi_dbm=round(float(p), 6), matches_recorded=matches) for k, (e, p) in enumerate(zip(errors, powers))]
            print(f'path {path_seed} seed {model_seed}: replay {replayed_value:.1f}% vs recorded {recorded_value:.1f}%')
    output = ROOT / 'data/controller_traces/REVISED_UNIVERSAL_REPLAYS.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    description = ('Revised universal policy (U) replayed on the two traced development episodes with code/trace_episode.py '
                   'and antenna_tracking.numpy_policy. Model hashes match the targeted_parent entries in '
                   'data/independent_confirmation/EVALUATION_PROTOCOL_LOCK.json. Recorded values come from '
                   'data/full_validation/REVISED_VALIDATION_EPISODES.csv.')
    output.with_suffix('.json').write_text(json.dumps(dict(description=description, episodes=summary, output_sha256={
        output.name: hashlib.sha256(output.read_bytes()).hexdigest()}), indent=2))
    print(f'Saved {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', action='append', default=[], help='Traced path seed (file name in data/controller_traces/paths)')
    parser.add_argument('--checkpoint', action='append', default=[], type=Path, help='Saved DQN model; repeat for several seeds')
    parser.add_argument('--label', default='Replayed DQN')
    parser.add_argument('--output', type=Path, default=ROOT / 'figures' / 'failure_traces_revised.pdf')
    parser.add_argument('--sb3', action='store_true', help='Load models with Stable-Baselines3 instead of NumPy')
    parser.add_argument('--revised-models', type=Path, nargs='?', const=ROOT / 'models' / 'revised_universal',
                        help='Rebuild the revised-policy replay data (default folder: models/revised_universal)')
    args = parser.parse_args()
    if args.revised_models:
        rebuild_revised_replays(args.revised_models)
        return
    if not args.path:
        parser.error('give at least one --path, or --revised-models')

    models = [load_model(path, args.sb3) for path in args.checkpoint]
    fig, axes = plt.subplots(2, len(args.path), figsize=(3.6 * len(args.path), 3.9), sharex=True, squeeze=False, layout='constrained')
    rows = []
    for column, path_seed in enumerate(args.path):
        recorded = load_trace(path_seed)
        trajectory = rebuild_trajectory(recorded)
        check_rebuild(recorded, trajectory)
        trace, field, families = recorded['trace'], recorded['fields'], recorded['families']
        minutes = trace[0, :, field['t_s']] / 60
        error_ax, power_ax = axes[0, column], axes[1, column]
        classical = families.index('Probe25_recovery')
        error_ax.plot(minutes, np.maximum(trace[classical, :, field['error_after']], 0.05), color=COLORS['classical'], lw=0.9, label='Classical')
        for number, index in enumerate(i for i, name in enumerate(families) if name == 'Alignment25_recovery'):
            error_ax.plot(minutes, np.maximum(trace[index, :, field['error_after']], 0.05), color=COLORS['original'], lw=0.5, alpha=0.6,
                          label='Original DQN' if number == 0 else None)
        replayed = []
        for number, (path, model) in enumerate(zip(args.checkpoint, models)):
            errors, powers = replay(trajectory, SignalFloorRecoveryController(model), recorded['sensor_seed'])
            replayed.append((errors, powers))
            error_ax.plot(minutes, np.maximum(errors, 0.05), color=COLORS['replayed'], lw=0.7, label=args.label if number == 0 else None)
            rows += [dict(path=path_seed, checkpoint=path.name, decision=k + 1, error_deg=e, rssi_dbm=p) for k, (e, p) in enumerate(zip(errors, powers))]
        error_ax.axhline(3, color='black', ls='--', lw=0.7)
        error_ax.set_yscale('log')
        error_ax.set_ylim(0.1, 200)
        error_ax.set_ylabel('Pointing error (deg)')
        title = f'Path {path_seed}'
        if replayed:
            title += f"\n{args.label}: {np.mean([100 * np.mean(e <= 3) for e, _ in replayed]):.1f}% within 3 deg"
        error_ax.set_title(title, fontsize=8)
        power_ax.plot(minutes, trace[classical, :, field['observed_rssi_after']], color=COLORS['classical'], lw=0.7)
        if replayed:
            middle = int(np.argsort([np.mean(e <= 3) for e, _ in replayed])[len(replayed) // 2])
            power_ax.plot(minutes, replayed[middle][1], color=COLORS['replayed'], lw=0.7)
        power_ax.axhline(-110, color='black', ls='--', lw=0.7)
        power_ax.set_ylabel('Measured RSSI (dBm)')
        power_ax.set_xlabel('Time (min)')
        range_ax = power_ax.twinx()
        range_ax.plot(minutes, trace[0, :, field['range_m']] / 1000, color=COLORS['range'], lw=0.9, ls=':')
        range_ax.set_ylabel('Range (km)', color=COLORS['range'])
    axes[0, 0].legend(frameon=False, loc='lower right', fontsize=7)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches='tight')
    if rows:
        with args.output.with_suffix('.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
