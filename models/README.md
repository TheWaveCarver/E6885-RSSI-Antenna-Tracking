# Trained models

The 150 DQN models evaluated in the report, one file per training seed (7, 21, 42, 101, 202) and, for specialists, per category.

| Folder | Report name | Models | How it was trained |
|---|---|---|---|
| `original_universal/` | U0 | 5 | Smooth-RSSI reward for 600k decisions, then alignment reward for 1.5M decisions at learning rate 1e-4, on all 14 categories |
| `original_specialists/<Category>/` | S0 | 70 | U0 fine-tuned for 300k decisions on one category at learning rate 1e-4 |
| `revised_universal/` | U | 5 | U0 continued for 100k decisions at learning rate 1e-5 with half of the episodes from gliders and balloons |
| `revised_specialists/<Category>/` | S | 70 | U fine-tuned on one category at learning rate 1e-5 or 3e-5, with or without a 20% mix of other categories; the checkpoint chosen on development paths |

`MODEL_INDEX.csv` lists every file with its family, category, seed, training run, size and SHA-256 hash. The `lock_key` column is the model's entry in `data/independent_confirmation/EVALUATION_PROTOCOL_LOCK.json`, which recorded these hashes before the fresh confirmation paths were generated. To check them:

```sh
python code/verify_models.py
```

Each file is a Stable-Baselines3 DQN model (`MlpPolicy`, 28 inputs, two hidden layers of 128 ReLU units, 25 actions). Load it with

```python
from stable_baselines3 import DQN
model = DQN.load("models/revised_universal/seed_7.zip", device="cpu")
```

or, without PyTorch,

```python
from antenna_tracking.numpy_policy import NumpyDQNPolicy   # run from the code/ folder
model = NumpyDQNPolicy.load("models/revised_universal/seed_7.zip")
```

Both give the greedy action with `model.predict(observation, deterministic=True)`. In the evaluated controllers the policy runs inside the signal-floor recovery rule (`SignalFloorRecoveryController` in `code/antenna_tracking/controllers.py`); `code/trace_episode.py` shows how to replay a model on a recorded episode.
