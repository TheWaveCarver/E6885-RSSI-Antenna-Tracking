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
| `figures/` | Figures in PDF and PNG |
| `documentation/tables/` | Numerical tables behind the report |

## Reproduce the reported numbers

Python 3.11 or later:

```sh
python -m pip install -r code/requirements-analysis.txt
python code/reproduce_results.py            # checks data hashes, rebuilds tables, intervals and figures
python code/plot_development_diagnostics.py # learning curves, seed, rate, trace, motion-envelope, geometry and RF figures
python code/generate_latex_tables.py        # writes the LaTeX tables for both reports
python code/test_reference_implementation.py
python code/demo_tracking.py
```

`reproduce_results.py` ends with `RESULT REPRODUCTION PASS` if every number matches the recorded results. These scripts use the included result files only; they do not train or run models.

`test_reference_implementation.py` checks that `antenna_tracking/` produces the same actions, rewards and episode results as the original experiment code in the archive.

## Training

`code/train_dqn.py` trains one stage at a time (smooth-RSSI reward, alignment reward, targeted continuation, then category specialists) with the network, hyperparameters and exploration schedules listed in Appendix A of the report. It needs `code/requirements-training.txt` and a CSV of training paths (`path,category`, each path an `.npz` file with a 9001-by-3 `xyz` array). Run `python code/train_dqn.py --help` for the stages and options.

The reported models were trained by the original scripts in `archive/original_experiment_scripts.zip`; `train_dqn.py` uses the same settings in readable form. The original scripts keep the names and folder layout of the original project because the receipts in `data/` check them by name and hash. `python code/run_experiment.py list` shows the experiments by readable name; running one needs the original project folder (`--root`).

`code/trace_episode.py` rebuilds any of the 46 traced development episodes in `data/controller_traces` (45 reproduce the recorded classical trace exactly) and replays them with saved models. Only the original universal policy was traced during development; the revised universal traces in the failure-trace figure are replays of the five locked revised models, saved in `data/controller_traces/REVISED_UNIVERSAL_REPLAYS.csv`. Nine of the ten replays reproduce the recorded validation availability exactly; glider seed 202 gives 16.7% instead of 25.0%. The replays use `code/antenna_tracking/numpy_policy.py`, which evaluates a saved Stable-Baselines3 Q-network with NumPy, so they run without PyTorch (`--sb3` uses Stable-Baselines3 instead).

## Not included

The 63,000 trajectory arrays and the 150 trained model files are too large for this repository and stay on the original project machine. The archive includes an export tool that verifies their hashes against the recorded catalogs and packages them. The trajectory generator and every recorded seed are included, and `data/representative_replays/` has 42 regenerated example paths.

## AI use

ChatGPT and Claude assisted with code, figures and tables, report formatting and editing, as described in the AI Usage Statement in the report.
