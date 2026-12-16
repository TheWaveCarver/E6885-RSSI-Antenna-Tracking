"""Re-run the DQN training stages with loss, return and Q-value logging.

The original training scripts saved checkpoints but did not log the temporal-difference (TD)
loss or the training return. This script repeats each training stage of the reported models
from the same parent model, with the same environment, hyperparameters, exploration schedule,
seed and budget, and records every 1/50 of the budget:

  mean TD loss (Huber) of the gradient updates, mean and count of training-episode returns,
  exploration rate, and the mean maximum Q-value on a fixed probe set of 2,000 observations.

It also compares the re-run network with the evaluated model at the same point (for the
original stages the final model, for the revised stages the selected checkpoint).

It must run inside the original project folder, because it uses the original training data
loader and environment (80a_benchmark_bounded_training.py) and the original parent models:

  python code/logged_training_rerun.py --root "/path/to/E6885_Tracking_Fresh_Start" --workers 4

Results go to data/training_curves/ in this repository (one CSV and one JSON per job). A
finished job is skipped on the next run, so an interrupted run can be restarted.

Stages (job families), with the settings of the original scripts:
  rss                  5 jobs   600,000 decisions  new network, smooth-RSSI reward
  alignment            5 jobs 1,500,000 decisions  from rss, alignment reward
  specialists         70 jobs   300,000 decisions  from alignment, one category, eps 0.30->0.05 over 20%
  targeted             5 jobs   300,000 decisions  from alignment, lr 1e-5, 50% glider/balloon episodes
                                                    (evaluated model: checkpoint at 100,000)
  revised_specialists 70 jobs   100,000 decisions  from targeted, selected variant per category
                                                    (evaluated model: selected checkpoint)
"""
import os

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import csv
import hashlib
import importlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / 'data' / 'training_curves'
SEEDS = (7, 21, 42, 101, 202)
FAMILIES = ('rss', 'alignment', 'specialists', 'targeted', 'revised_specialists')
DESIGN = 'results/new/bounded_15min_design'
ORIGINAL_CAMPAIGN = f'{DESIGN}/step80b_82_training_campaign/models'
TARGETED_JOBS = f'{DESIGN}/step89e2_targeted_universal_pilot/jobs'
SPECIALIST_JOBS = f'{DESIGN}/step89fg_final_specialist_campaign/jobs'
VARIANT_SETTINGS = {'lr3e5': (3e-5, 0.0), 'lr1e5': (1e-5, 0.0), 'lr3e5_mix20': (3e-5, 0.2)}
POINTS_PER_CURVE = 50
PROBE_SIZE = 2000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan():
    """All jobs, with parent and evaluated model paths relative to the original project folder."""
    lock = json.loads((REPO / 'data/independent_confirmation/EVALUATION_PROTOCOL_LOCK.json').read_text())['models']
    index = list(csv.DictReader((REPO / 'models/MODEL_INDEX.csv').open()))
    categories = sorted({row['category'] for row in index if row['category'] != 'All'})
    jobs = []
    for seed in SEEDS:
        jobs.append(dict(id=f'rss__{seed}', family='rss', seed=seed, category=None, budget=600_000,
                         parent=None, reference=f'{ORIGINAL_CAMPAIGN}/rss__{seed}/FINAL_MODEL.zip', reference_sha256=None,
                         compare_at=600_000))
        jobs.append(dict(id=f'alignment__{seed}', family='alignment', seed=seed, category=None, budget=1_500_000,
                         parent=f'{ORIGINAL_CAMPAIGN}/rss__{seed}/FINAL_MODEL.zip',
                         reference=lock[f'alignment__{seed}']['relative_model_path'],
                         reference_sha256=lock[f'alignment__{seed}']['model_sha256'], compare_at=1_500_000))
        jobs.append(dict(id=f'targeted__{seed}', family='targeted', seed=seed, category=None, budget=300_000,
                         parent=lock[f'alignment__{seed}']['relative_model_path'],
                         reference=lock[f'targeted_parent__{seed}']['relative_model_path'],
                         reference_sha256=lock[f'targeted_parent__{seed}']['model_sha256'], compare_at=100_000,
                         learning_rate=1e-5, mix=0.5))
        for category in categories:
            key = category.replace(' ', '_')
            jobs.append(dict(id=f'specialists__{seed}__{key}', family='specialists', seed=seed, category=category,
                             budget=300_000, parent=lock[f'alignment__{seed}']['relative_model_path'],
                             reference=lock[f'specialists__{seed}__{key}']['relative_model_path'],
                             reference_sha256=lock[f'specialists__{seed}__{key}']['model_sha256'], compare_at=300_000))
            reference = lock[f'revised_specialist__{seed}__{key}']
            match = re.search(r'jobs/([a-z0-9_]+?)__\d+__[^/]+/checkpoint_(\d+)\.zip$', reference['relative_model_path'])
            variant, checkpoint = match.group(1), int(match.group(2))
            learning_rate, mix = VARIANT_SETTINGS[variant]
            jobs.append(dict(id=f'revised_specialists__{seed}__{key}', family='revised_specialists', seed=seed,
                             category=category, budget=100_000,
                             parent=lock[f'targeted_parent__{seed}']['relative_model_path'],
                             reference=reference['relative_model_path'], reference_sha256=reference['model_sha256'],
                             compare_at=checkpoint, learning_rate=learning_rate, mix=mix, variant=variant))
    return jobs


def import_original(root):
    """The original data loader and environment, imported from the original project folder."""
    here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry or '.').resolve() != here]  # avoid name clashes with this folder
    sys.path.insert(0, str(root))
    os.chdir(root)
    benchmark = importlib.import_module('80a_benchmark_bounded_training')
    return benchmark


def run_job(job, root):
    import torch
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import get_linear_fn

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    benchmark = import_original(root)
    # Load the evaluated model first: SB3 reseeds the global random generators when a model is
    # loaded, so the training model below must be created or loaded last, as in the original runs.
    reference = root / job['reference']
    if job['reference_sha256'] and sha256(reference) != job['reference_sha256']:
        raise RuntimeError(f'Evaluated model changed: {reference}')
    reference_weights = {k: v.clone() for k, v in DQN.load(str(reference), device='cpu').policy.state_dict().items()}
    catalog = benchmark.Catalog()
    Env, _, _ = benchmark.interfaces()

    if job['family'] == 'targeted':
        focus = ('Glider', 'Hot Air Balloon')

        class TrainingEnv(Env):  # as in the targeted-universal script: 50% glider or balloon episodes
            def __init__(self):
                super().__init__(catalog, 'alignment', None)
                self.mix_rng = np.random.default_rng(job['seed'] + 890502)
                self.episode_counts = Counter()

            def reset(self, *, seed=None, options=None):
                if seed is not None:
                    self.mix_rng = np.random.default_rng(int(seed) + 890502)
                u = self.mix_rng.random()
                base = catalog.categories[int(self.mix_rng.integers(len(catalog.categories)))]
                chosen = focus[int(self.mix_rng.integers(len(focus)))]
                self.category = chosen if u < job['mix'] else base
                try:
                    observation, info = super().reset(seed=seed, options=options)
                    self.episode_counts[self.category] += 1
                    return observation, info
                finally:
                    self.category = None
        env = TrainingEnv()
    elif job['family'] == 'revised_specialists' and job['mix']:
        class TrainingEnv(Env):  # as in the final specialist script: 20% of episodes from any category
            def __init__(self):
                super().__init__(catalog, 'alignment', job['category'])
                self.mix_rng = np.random.default_rng(job['seed'] + 890400)
                self.episode_counts = Counter()

            def reset(self, *, seed=None, options=None):
                if seed is not None:
                    self.mix_rng = np.random.default_rng(int(seed) + 890400)
                original = self.category
                mixed = bool(self.mix_rng.random() < job['mix'])
                self.category = None if mixed else original
                try:
                    observation, info = super().reset(seed=seed, options=options)
                    self.episode_counts['other_category' if mixed else 'own_category'] += 1
                    return observation, info
                finally:
                    self.category = original
        env = TrainingEnv()
    else:
        reward = 'rss' if job['family'] == 'rss' else 'alignment'
        env = Env(catalog, reward, job['category'])

    if job['parent'] is None:
        model = DQN('MlpPolicy', env, seed=job['seed'], device='cpu', policy_kwargs={'net_arch': [128, 128]}, verbose=0,
                    **benchmark.HYPER)
    else:
        extra = {'custom_objects': {'learning_rate': job['learning_rate']}} if 'learning_rate' in job else {}
        model = DQN.load(str(root / job['parent']), env=env, device='cpu', force_reset=True, **extra)
        if job['family'] == 'specialists':
            model.exploration_initial_eps, model.exploration_final_eps, model.exploration_fraction = .30, .05, .20
            model.exploration_schedule = get_linear_fn(.30, .05, .20)
        elif job['family'] in ('targeted', 'revised_specialists'):
            fraction = .20 if job['family'] == 'targeted' else .60
            model.exploration_initial_eps, model.exploration_final_eps, model.exploration_fraction = .30, .05, fraction
            model.exploration_schedule = get_linear_fn(.30, .05, fraction)
            for group in model.policy.optimizer.param_groups:
                group['lr'] = job['learning_rate']
        model.exploration_rate = model.exploration_initial_eps
    if model.action_space.n != 25 or model.observation_space.shape != (28,):
        raise RuntimeError('Unexpected policy interface')

    bin_size = job['budget'] // POINTS_PER_CURVE
    losses, returns, rows, comparison = [], [], [], {}
    state = dict(episode_return=0.0, probe=None, start=time.monotonic())
    original_train = model.train

    def logged_train(*args, **kwargs):
        original_train(*args, **kwargs)
        value = model.logger.name_to_value.get('train/loss')
        if value is not None:
            losses.append(float(value))
    model.train = logged_train

    def mean_max_q():
        if state['probe'] is None:
            return float('nan')
        with torch.no_grad():
            q_values = model.q_net(torch.as_tensor(state['probe'], dtype=torch.float32))
        return float(q_values.max(dim=1).values.mean())

    def compare():
        weights = model.policy.state_dict()
        comparison.update(step=int(model.num_timesteps),
                          identical=all(torch.equal(weights[k], reference_weights[k]) for k in weights),
                          max_abs_difference=max(float((weights[k] - reference_weights[k]).abs().max()) for k in weights))

    class Recorder(BaseCallback):
        def _on_rollout_start(self):
            if int(self.model.num_timesteps) == job['compare_at'] and not comparison:
                compare()

        def _on_step(self):
            state['episode_return'] += float(self.locals['rewards'][0])
            if bool(self.locals['dones'][0]):
                returns.append(state['episode_return'])
                state['episode_return'] = 0.0
            step = int(self.num_timesteps)
            if state['probe'] is None and self.model.replay_buffer.size() >= PROBE_SIZE:
                state['probe'] = np.array(self.model.replay_buffer.observations[:PROBE_SIZE, 0], dtype=np.float32)
            if step % bin_size == 0:
                rows.append(dict(job=job['id'], family=job['family'], seed=job['seed'], category=job['category'] or 'All',
                                 decisions=step, td_loss=float(np.mean(losses)) if losses else float('nan'),
                                 gradient_updates=len(losses), episodes=len(returns),
                                 episode_return=float(np.mean(returns)) if returns else float('nan'),
                                 exploration_rate=float(self.model.exploration_rate), mean_max_q=mean_max_q(),
                                 elapsed_s=round(time.monotonic() - state['start'], 1)))
                losses.clear()
                returns.clear()
            return True

    model.learn(total_timesteps=job['budget'], reset_num_timesteps=True, callback=Recorder(), progress_bar=False)
    if not comparison and job['compare_at'] == job['budget']:
        compare()
    env.close()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = OUTPUT / f'{job["id"]}.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import stable_baselines3
    summary = dict(job=job, status='complete', decisions=int(model.num_timesteps),
                   comparison_with_evaluated_model=comparison, episode_mix=dict(getattr(env, 'episode_counts', {})),
                   elapsed_s=round(time.monotonic() - state['start'], 1),
                   versions=dict(python=sys.version.split()[0], torch=torch.__version__, sb3=stable_baselines3.__version__,
                                 numpy=np.__version__),
                   curve_sha256=sha256(table))
    (OUTPUT / f'{job["id"]}.json').write_text(json.dumps(summary, indent=2))


def finished(job):
    path = OUTPUT / f'{job["id"]}.json'
    return path.exists() and json.loads(path.read_text()).get('status') == 'complete'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='Original project folder (holds results/ and the original scripts)')
    parser.add_argument('--workers', type=int, default=4, help='Jobs run in parallel, one CPU core each (default 4)')
    parser.add_argument('--families', default=','.join(FAMILIES), help='Comma-separated subset of: ' + ', '.join(FAMILIES))
    parser.add_argument('--list', action='store_true', help='List the jobs and exit')
    parser.add_argument('--job', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    jobs = {job['id']: job for job in plan()}

    if args.job:
        run_job(jobs[args.job], root)
        return

    families = [name.strip() for name in args.families.split(',') if name.strip()]
    unknown = set(families) - set(FAMILIES)
    if unknown:
        parser.error(f'unknown families: {sorted(unknown)}')
    selected = sorted((job for job in jobs.values() if job['family'] in families), key=lambda job: -job['budget'])
    if args.list:
        for job in selected:
            print(job['id'], job['budget'], job['parent'] or 'new network')
        print(f'{len(selected)} jobs, {sum(job["budget"] for job in selected):,} decisions')
        return

    for name in ('80a_benchmark_bounded_training.py', DESIGN):
        if not (root / name).exists():
            raise SystemExit(f'{root} does not look like the original project folder (missing {name})')
    missing = [job['id'] for job in selected if not (root / job['reference']).exists()
               or (job['parent'] and not (root / job['parent']).exists())]
    if missing:
        raise SystemExit(f'Parent or evaluated model files missing for {len(missing)} jobs, e.g. {missing[:3]}')

    pending = [job for job in selected if not finished(job)]
    total = sum(job['budget'] for job in pending)
    print(f'{len(selected)} jobs selected, {len(selected) - len(pending)} already finished, {len(pending)} to run '
          f'({total:,} decisions) with {args.workers} workers')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    active, failed, start, done_decisions = {}, [], time.monotonic(), 0
    while pending or active:
        for job_id, (process, log, job) in list(active.items()):
            if process.poll() is None:
                continue
            log.close()
            del active[job_id]
            if process.returncode == 0 and finished(job):
                done_decisions += job['budget']
                summary = json.loads((OUTPUT / f'{job_id}.json').read_text())['comparison_with_evaluated_model']
                note = 'identical to evaluated model' if summary.get('identical') else \
                    f'max weight difference from evaluated model {summary.get("max_abs_difference", float("nan")):.3g}'
                print(f'done   {job_id} ({note})')
            else:
                failed.append(job_id)
                print(f'FAILED {job_id}; see {OUTPUT / (job_id + ".log")}')
        while pending and len(active) < args.workers:
            job = pending.pop(0)
            log = (OUTPUT / f'{job["id"]}.log').open('w')
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--root', str(root), '--job', job['id']],
                                       stdout=log, stderr=subprocess.STDOUT)
            active[job['id']] = (process, log, job)
            print(f'start  {job["id"]} ({job["budget"]:,} decisions)')
        elapsed = time.monotonic() - start
        if done_decisions and int(elapsed) % 60 == 0:
            rate = done_decisions / elapsed
            remaining = sum(job['budget'] for job in pending) + sum(job['budget'] for _, _, job in active.values())
            print(f'       {elapsed / 60:.0f} min elapsed, about {remaining / rate / 60:.0f} min left')
        time.sleep(1)
    if failed:
        raise SystemExit(f'{len(failed)} jobs failed: {failed}. Fix the cause and run the same command again.')
    print(f'All jobs finished. Curves are in {OUTPUT}')


if __name__ == '__main__':
    main()
