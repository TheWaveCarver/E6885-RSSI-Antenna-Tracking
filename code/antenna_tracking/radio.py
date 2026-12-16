"""Received-power model.

-65 dBm at 1 km, 20 log10 range loss, quadratic beam loss (3 dB at 3 deg)
capped at 35 dB, and 1 dB Gaussian measurement noise.
"""
import numpy as np


def received_power(antenna_azimuth_deg, antenna_elevation_deg,
                   target_azimuth_deg, target_elevation_deg, range_m, rng):
    antenna_azimuth_rad = np.radians(antenna_azimuth_deg)
    antenna_elevation_rad = np.radians(antenna_elevation_deg)
    target_azimuth_rad = np.radians(target_azimuth_deg)
    target_elevation_rad = np.radians(target_elevation_deg)
    cosine_error = (np.sin(antenna_elevation_rad) * np.sin(target_elevation_rad)
                    + np.cos(antenna_elevation_rad) * np.cos(target_elevation_rad)
                    * np.cos(antenna_azimuth_rad - target_azimuth_rad))
    pointing_error_deg = np.degrees(np.arccos(np.clip(cosine_error, -1.0, 1.0)))
    pointing_loss_db = min(12.0 * (pointing_error_deg / 6.0) ** 2, 35.0)
    range_loss_db = 20.0 * np.log10(max(range_m, 1.0) / 1000.0)
    ideal_power_dbm = -65.0 - range_loss_db - pointing_loss_db
    measured_power_dbm = ideal_power_dbm + rng.normal(0.0, 1.0)
    return measured_power_dbm, ideal_power_dbm, pointing_error_deg
