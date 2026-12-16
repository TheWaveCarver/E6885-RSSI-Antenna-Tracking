"""Training rewards.

alignment_reward needs the true pointing error from the simulator, so it is
only used during training; the policy never sees that error.
"""
import numpy as np


def movement_cost(command_deg):
    delta_azimuth_deg, delta_elevation_deg = command_deg
    return abs(delta_azimuth_deg) + abs(delta_elevation_deg) / 0.5


def rssi_reward(measured_power_dbm, command_deg):
    return float(0.5 * (1.0 + np.tanh((measured_power_dbm + 85.0) / 18.0))
                 - 0.01 * movement_cost(command_deg))


def alignment_reward(pointing_error_deg, command_deg):
    if not np.isfinite(pointing_error_deg) or not 0 <= pointing_error_deg <= 180:
        raise ValueError('Invalid simulator pointing error')
    fine_term = 0.55 * np.exp(-(pointing_error_deg / 4.0) ** 2)
    coarse_term = 0.25 * np.exp(-pointing_error_deg / 25.0)
    lock_bonus = 0.45 * float(pointing_error_deg <= 3.0)
    return float(fine_term + coarse_term + lock_bonus - 0.003 * movement_cost(command_deg))
