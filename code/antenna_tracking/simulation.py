"""Play back a 900 s path at the 3 s decision points and score a controller.

The controller sees only the 28-value observation history; the true pointing
error is used for the reward and the metrics.
"""
from collections import deque
import numpy as np
from .configuration import ACTION_COMMANDS_DEG, DECISIONS_PER_EPISODE, TICKS_PER_DECISION
from .geometry import target_angles, motor_endpoint, wrapped_delta
from .radio import received_power
from .observations import observation_frame, sensor
from .rewards import alignment_reward


class AntennaPlayback:
    def __init__(self, trajectory_xyz_m):
        self.trajectory_xyz_m = np.array(trajectory_xyz_m, dtype=np.float64, copy=True)
        if self.trajectory_xyz_m.shape != (9001, 3) or not np.isfinite(self.trajectory_xyz_m).all():
            raise ValueError('Expected finite 9001-by-3 trajectory')
        self.trajectory_xyz_m.setflags(write=False)
        self.history = deque(maxlen=4)
        self.decision_index = None

    def _measure(self):
        target_azimuth_deg, target_elevation_deg, range_m = target_angles(
            self.trajectory_xyz_m[self.decision_index * TICKS_PER_DECISION])
        return received_power(self.azimuth_deg, self.elevation_deg,
                              target_azimuth_deg, target_elevation_deg, range_m, self.noise_rng)

    def _observation(self):
        return np.concatenate(self.history).astype(np.float32)

    def reset(self, seed):
        reset_rng = np.random.default_rng(seed)
        self.decision_index = 0
        target_azimuth_deg, target_elevation_deg, _ = target_angles(self.trajectory_xyz_m[0])
        self.azimuth_deg = (target_azimuth_deg + reset_rng.uniform(-2, 2)) % 360.0
        self.elevation_deg = float(np.clip(target_elevation_deg + reset_rng.uniform(-1.5, 1.5), -5, 80))
        self.noise_rng = np.random.default_rng(int(reset_rng.integers(0, 2**31 - 1)))
        self.previous_power_dbm, _, _ = self._measure()
        frame = observation_frame(self.azimuth_deg, self.elevation_deg,
                                  self.previous_power_dbm, 0.0, (0, 0))
        self.history.clear()
        self.history.extend(frame.copy() for _ in range(4))
        return self._observation()

    def advance(self, action_id):
        if self.decision_index is None or self.decision_index >= DECISIONS_PER_EPISODE:
            raise RuntimeError('Reset before advancing')
        self.azimuth_deg, self.elevation_deg = motor_endpoint(self.azimuth_deg, self.elevation_deg, action_id)
        self.decision_index += 1
        measured_power_dbm, ideal_power_dbm, pointing_error_deg = self._measure()
        command_deg = ACTION_COMMANDS_DEG[action_id]
        frame = observation_frame(self.azimuth_deg, self.elevation_deg, measured_power_dbm,
                                  measured_power_dbm - self.previous_power_dbm, command_deg)
        self.previous_power_dbm = measured_power_dbm
        self.history.append(frame)
        diagnostics = {'pointing_error_deg': float(pointing_error_deg),
                       'measured_rssi_dbm': float(measured_power_dbm),
                       'ideal_rssi_dbm': float(ideal_power_dbm)}
        return self._observation(), alignment_reward(pointing_error_deg, command_deg), diagnostics


def evaluate_trajectory(trajectory_xyz_m, controller, reset_seed):
    """Run one controller on one path and return availability and error metrics."""
    playback = AntennaPlayback(trajectory_xyz_m)
    observation = playback.reset(reset_seed)
    pointing_errors_deg, measured_powers_dbm = [], []
    motor_travel_deg = 0.0
    for _ in range(DECISIONS_PER_EPISODE):
        previous_pointing_deg, _ = sensor(observation)
        action_id = controller.act(observation)
        observation, _, diagnostics = playback.advance(action_id)
        current_pointing_deg, _ = sensor(observation)
        motor_travel_deg += abs(wrapped_delta(current_pointing_deg[0], previous_pointing_deg[0])) + abs(current_pointing_deg[1] - previous_pointing_deg[1])
        pointing_errors_deg.append(diagnostics['pointing_error_deg'])
        measured_powers_dbm.append(diagnostics['measured_rssi_dbm'])
    errors_deg = np.asarray(pointing_errors_deg)
    return {'within_3deg_pct': float(100 * np.mean(errors_deg <= 3)),
            'mean_error_deg': float(errors_deg.mean()),
            'p90_error_deg': float(np.percentile(errors_deg, 90)),
            'mean_measured_rssi_dbm': float(np.mean(measured_powers_dbm)),
            'motor_travel_deg': float(motor_travel_deg),
            'recovery_search_pct': float(100 * getattr(controller, 'search_actions', 0) / DECISIONS_PER_EPISODE),
            'recovery_activations': int(getattr(controller, 'activations', 0))}
