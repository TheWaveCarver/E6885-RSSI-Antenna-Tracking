# Reinforcement Learning for RSSI-Based Antenna Tracking

ELEN E6885 Reinforcement Learning, Columbia University, December 2026. Tyler Carrara.

A mechanically steered directional antenna has to keep pointing at a moving transmitter using only received signal strength (RSSI) and its own past commands. This project trains a deep Q-network (DQN) with 25 discrete steering actions on a simulated two-axis antenna with azimuth and elevation rate limits, and compares it with a classical probe-and-select controller that uses the same actions and the same loss-of-signal recovery. Paths come from 14 motion categories (hikers, cars, trains, boats, quadcopters, helicopters, gliders, balloons and others), each 15 minutes long.

## Main result

Fresh confirmation set of 7,000 paths, generated after all models and the analysis plan were frozen:

| Controller | Within 3 deg | Mean error | 90th-pct error | Motor travel |
|---|---|---|---|---|
| Classical probe-and-select | 53.5% | 5.45 deg | 12.7 deg | 1234 deg |
| Universal DQN | 77.2% | 4.93 deg | 12.4 deg | 501 deg |
| Category-specialist DQN | 79.7% | 3.93 deg | 8.9 deg | 481 deg |

The gain over the classical controller holds for each of the five training seeds. The specialist-over-universal gain (+2.5 points on average) is not consistent across seeds, but specialization reduces the seed-to-seed spread. Gliders are the one category where the classical controller is still better at nominal range; the report links this to fast, close passes that combine azimuth and elevation motion, and to an RSSI signal that stays strong when the antenna is mispointed.

## Reports

- `documentation/Official_Report.pdf`: course report (5 pages of main text, ICML two-column format)
- `documentation/Detailed_Report.pdf`: the same report plus a technical supplement
- `documentation/latex/`: LaTeX sources for both

## Repository layout

| Path | Contents |
|---|---|
| `code/antenna_tracking/` | Simulator, RF model, observations, rewards, classical controller and the Gymnasium training environment |
| `code/train_dqn.py` | DQN training with the settings used in the report (one stage per run) |
| `code/*.py` | Scripts to reproduce the results, make figures and tables, run a demo and run the parity tests |
| `archive/original_experiment_scripts.zip` | The original experiment scripts exactly as they were run, with a hash index |
| `data/` | Per-episode and per-path results for every experiment, with SHA-256 receipts (see `data/README.md`) |
| `models/` | The 150 trained DQN models behind the reported results, with an index (see `models/README.md`) |
| `figures/` | Figures in PDF and PNG |
| `documentation/tables/` | Numerical tables behind the report |

## Reproduce the reported numbers

Python 3.11 or later:

```sh
python -m pip install -r code/requirements-analysis.txt
python code/reproduce_results.py            # checks data hashes, rebuilds tables, intervals and figures
python code/plot_development_diagnostics.py # learning and training curves, seed, rate, trace, motion-envelope, geometry and RF figures
python code/generate_latex_tables.py        # writes the LaTeX tables for both reports
python code/test_reference_implementation.py
python code/verify_models.py               # checks the 150 models against the evaluation lock
python code/demo_tracking.py
```

`reproduce_results.py` ends with `RESULT REPRODUCTION PASS` if every number matches the recorded results. These scripts use the included result files only; they do not train or run models. `verify_models.py` ends with `MODEL VERIFICATION PASS` if every model file has the hash recorded in the evaluation lock, which was written before the fresh confirmation paths were generated.

`test_reference_implementation.py` checks that `antenna_tracking/` produces the same actions, rewards and episode results as the original experiment code in the archive.

## Training

`code/train_dqn.py` trains one stage at a time (smooth-RSSI reward, alignment reward, targeted continuation, then category specialists) with the network, hyperparameters and exploration schedules listed in Appendix A of the report. It needs `code/requirements-training.txt` and a CSV of training paths (`path,category`, each path an `.npz` file with a 9001-by-3 `xyz` array). Run `python code/train_dqn.py --help` for the stages and options.

The reported models were trained by the original scripts in `archive/original_experiment_scripts.zip`; `train_dqn.py` uses the same settings in readable form. The original scripts keep the names and folder layout of the original project because the receipts in `data/` check them by name and hash. `python code/run_experiment.py list` shows the experiments by readable name; running one needs the original project folder (`--root`).

`code/trace_episode.py` rebuilds any of the 46 traced development episodes in `data/controller_traces` (45 reproduce the recorded classical trace exactly) and replays them with saved models. Only the original universal policy was traced during development; the revised universal traces in the failure-trace figure are replays of the five locked revised models, saved in `data/controller_traces/REVISED_UNIVERSAL_REPLAYS.csv`. Nine of the ten replays reproduce the recorded validation availability exactly; glider seed 202 gives 16.7% instead of 25.0%. The replays use `code/antenna_tracking/numpy_policy.py`, which evaluates a saved Stable-Baselines3 Q-network with NumPy, so they run without PyTorch (`--sb3` uses Stable-Baselines3 instead).

## Training curves

The original training runs saved checkpoints but did not log the TD loss or the training return. `code/logged_training_rerun.py` repeats every training stage of the reported models (155 runs: the 150 evaluated models plus the five smooth-RSSI stages that start U0) from the same parent model, with the original environment, data, hyperparameters, exploration schedule and seed, and logs the mean TD loss, the mean training-episode return, the exploration rate and the mean maximum Q-value on 2,000 fixed probe states at 50 points per run. All 155 re-runs reproduced the saved networks exactly (identical weights), so the curves in `data/training_curves/` are the training histories of the evaluated models; each run's `.json` file records the comparison, the package versions and the hash of its curve file. The script must run inside the original project folder, because it uses the original training data and environment:

```sh
python code/logged_training_rerun.py --root /path/to/original/project --workers 4
```

The full re-run took about an hour with four workers. The curves are in Appendix C of both reports; the figure is drawn by `code/plot_development_diagnostics.py` and the summary table by `code/generate_latex_tables.py`.

## Trained models

`models/` holds the 150 models evaluated in the report (about 60 MB): 5 original universal (U0), 70 original specialists (S0), 5 revised universal (U) and 70 revised specialists (S), one per training seed and category. Each is a Stable-Baselines3 DQN file; `models/MODEL_INDEX.csv` lists the family, category, seed, training run and SHA-256 hash of every file. They can be loaded with Stable-Baselines3 (`DQN.load`) or, without PyTorch, with `code/antenna_tracking/numpy_policy.py`. Intermediate checkpoints, replay buffers and training logs are not included.

## Not included: trajectory paths

The 63,000 trajectory paths (28,000 training, 14,000 development, 14,000 original test and 7,000 fresh confirmation paths) are not in this repository because of their size. Each path stores 9,001 three-dimensional positions (15 minutes at 0.1 s) and takes about 165 KB compressed, so the full set is about 10 GB, far above GitHub's recommended repository size of 1 GB. The results do not depend on having them here: every table and figure is rebuilt from the per-episode results in `data/`, which record the seed and SHA-256 hash of every development, original test and confirmation path. The trajectory generator is included in the archive, so a path can be regenerated from its seed; the 42 example paths in `data/representative_replays/` were regenerated this way and match the recorded positions to within 10^-10 m (4 are bit-identical). `data/controller_traces/paths/` also holds the 46 development episodes used for the trace figures. The archive also includes the export tool that packages the full path set from the original project machine after checking every hash.

## AI use

ChatGPT and Claude assisted with code, figures and tables, report formatting and editing, as described in the AI Usage Statement in the report.
