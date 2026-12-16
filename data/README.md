# Data

Results from every experiment in the report. Each folder holds per-episode or per-path results, the protocol that fixed the experiment before it ran, and a `RECEIPT.json` listing the SHA-256 hash of each output. `code/reproduce_results.py` checks all of these hashes before rebuilding any table or figure.

| Folder | Contents |
|---|---|
| `independent_confirmation/` | The 7,000-path fresh confirmation: 147,000 episodes, paired paths, per-seed and per-category summaries |
| `original_benchmark/` | Results on the original 14,000-path test set |
| `full_validation/` | Development (validation) results for the final models |
| `learning_curves/`, `targeted_training/`, `stable_fine_tuning/` | Checkpoint evaluations during fine-tuning |
| `specialist_selection/` | The selected specialist configuration and checkpoint for each category |
| `geometry_audit/` | Range, speed and angular-rate statistics for every development path |
| `training_curves/` | Logged re-run of every training stage (155 runs): TD loss, training return, exploration rate and mean maximum Q-value at 50 points per run (`.csv`), with each run's settings, package versions and exact-match check against the saved network (`.json`); made with `code/logged_training_rerun.py` |
| `controller_traces/` | Per-decision traces for 46 development paths, and replays of the revised universal policy on two of them (`REVISED_UNIVERSAL_REPLAYS.csv`, made with `code/trace_episode.py`; the `.json` file lists model hashes and the match with the recorded availability) |
| `causal_diagnostics/`, `recovery_pilot/`, `history_pilot/`, `rf_robustness_pilot/`, `mechanical_sensitivity/` | Development diagnostics listed in Appendix A of the report |
| `glider_operating_envelope/` | The 200-path glider standoff experiment |
| `representative_replays/` | 42 regenerated example trajectories used by the demo and the path atlas |
| `study_design/` | Motion categories, subtypes and dataset quotas |
| `earlier_study/` | Results from an earlier, shorter version of the study |

A few files were renamed for readability after their receipts were written; `FILE_RENAMES.csv` maps the recorded names to the current ones, and the hash check follows it. The JSON protocols and receipts are kept exactly as recorded, so some of their internal fields use the labels from the original development workflow.
