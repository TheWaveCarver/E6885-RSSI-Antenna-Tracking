"""Check the 150 trained models in models/ against the evaluation lock.

Each file listed in models/MODEL_INDEX.csv must have the SHA-256 hash recorded for it in
data/independent_confirmation/EVALUATION_PROTOCOL_LOCK.json, which was written before the
fresh confirmation paths were generated. Each model is also loaded with NumPy to confirm
the Q-network shape (28 inputs, 25 actions).
"""
import csv
import hashlib
import json
from pathlib import Path

from antenna_tracking.numpy_policy import NumpyDQNPolicy

ROOT = Path(__file__).resolve().parents[1]


def main():
    lock = json.loads((ROOT / 'data/independent_confirmation/EVALUATION_PROTOCOL_LOCK.json').read_text())['models']
    rows = list(csv.DictReader((ROOT / 'models/MODEL_INDEX.csv').open()))
    problems = []
    for row in rows:
        path = ROOT / row['file']
        if not path.exists():
            problems.append(f'missing {row["file"]}')
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row['sha256'] or digest != lock[row['lock_key']]['model_sha256']:
            problems.append(f'hash mismatch {row["file"]}')
            continue
        policy = NumpyDQNPolicy.load(path)
        if policy.observation_space.shape != (28,) or policy.action_space.n != 25:
            problems.append(f'unexpected network shape {row["file"]}')
    unlisted = set(lock) - {row['lock_key'] for row in rows}
    problems += [f'locked model not in index: {key}' for key in sorted(unlisted)]
    counts = {}
    for row in rows:
        counts[row['family']] = counts.get(row['family'], 0) + 1
    for family, count in counts.items():
        print(f'{family}: {count} models')
    if problems:
        print('\n'.join(problems))
        raise SystemExit('MODEL VERIFICATION FAILED')
    print(f'MODEL VERIFICATION PASS ({len(rows)} models match the evaluation lock)')


if __name__ == '__main__':
    main()
