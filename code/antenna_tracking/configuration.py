"""Timing, actuator limits and the 25-action command table (action 0 is hold)."""
import numpy as np

PHYSICS_INTERVAL_S = 0.1
DECISION_INTERVAL_S = 3.0
EPISODE_DURATION_S = 900
TICKS_PER_DECISION = 30
DECISIONS_PER_EPISODE = 300
AZIMUTH_RATE_DEG_S = 2.0
ELEVATION_RATE_DEG_S = 1.0
ELEVATION_MIN_DEG = -5.0
ELEVATION_MAX_DEG = 80.0
HISTORY_FRAMES = 4
FRAME_FEATURES = 7
LOCK_THRESHOLD_DEG = 3.0
TRAINING_SEEDS = (7, 21, 42, 101, 202)
ACTION_SCALES_DEG = ((1.0, 0.5), (3.0, 1.5), (6.0, 3.0))
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
ACTION_COMMANDS_DEG = np.array([(0.0, 0.0)] + [
    (azimuth_scale * azimuth_sign, elevation_scale * elevation_sign)
    for azimuth_scale, elevation_scale in ACTION_SCALES_DEG
    for azimuth_sign, elevation_sign in DIRECTIONS
], dtype=np.float64)
ACTION_COMMANDS_DEG.setflags(write=False)
