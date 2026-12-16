# Code

## antenna_tracking/

Small modules that implement the simulation, the classical controller and the training environment:

- `configuration.py`: timing, slew limits and the 25-action command table
- `geometry.py`: target azimuth, elevation and range; motor endpoints; angle wrapping
- `radio.py`: received-power model (range loss, beam loss capped at 35 dB, 1 dB noise)
- `observations.py`: the seven-value observation frame and its decoding
- `rewards.py`: smooth RSSI reward and alignment reward used in training
- `controllers.py`: probe-and-select controller and the loss-of-signal recovery rule
- `simulation.py`: 900 s episode playback at the 3 s decision points and per-path metrics
- `environment.py`: Gymnasium environment for DQN training (universal, targeted and specialist sampling)
- `numpy_policy.py`: runs a saved Stable-Baselines3 DQN model (28-128-128-25 Q-network) with NumPy only, for replays without PyTorch

`test_reference_implementation.py` compares these modules with the original experiment code on 42 example paths (12,600 decisions), all 25 actions, 1,100 reward cases and 600 recovery cases.

## Scripts

| Script | Purpose |
|---|---|
| `train_dqn.py` | Train one DQN stage with the reported settings |
| `reproduce_results.py` | Check data hashes and rebuild the report tables, bootstrap intervals, seed-level contrasts and figures |
| `plot_development_diagnostics.py` | Learning and training curves, seed variation, rate dependence, failure traces, motion envelopes, geometry and RF figures |
| `logged_training_rerun.py` | Re-run every training stage with TD-loss, return and Q-value logging; runs inside the original project folder and checks each re-run against the saved network |
| `generate_latex_tables.py` | Write the LaTeX result tables into `documentation/latex/` |
| `test_reference_implementation.py` | Compare `antenna_tracking/` with the original code |
| `verify_models.py` | Check every model in `models/` against the hash recorded in the evaluation lock and confirm its network shape |
| `demo_tracking.py` | Run the probe controller (or a DQN checkpoint with `--checkpoint`) on one example path |
| `trace_episode.py` | Replay any of the 46 traced development episodes with saved DQN models and plot them against the recorded traces; `--revised-models` rebuilds the revised-policy replay data used in the failure-trace figure |
| `reconstruct_motion_atlas.py` | Regenerate the example paths shown in the report appendix |
| `run_experiment.py` | List the original experiments by readable name, or run one in the original project folder |
| `original_scripts.py` | Read or extract files from `archive/original_experiment_scripts.zip`, checking each hash |

`requirements-analysis.txt` covers everything except training; `requirements-training.txt` lists the versions used for training.
