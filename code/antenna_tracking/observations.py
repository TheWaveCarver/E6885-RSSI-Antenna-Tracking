"""Encode and decode the seven-value observation frame that the policy sees."""
import numpy as np


def observation_frame(azimuth_deg, elevation_deg, measured_power_dbm,
                      power_change_db, previous_command_deg):
    azimuth_rad = np.radians(azimuth_deg)
    delta_azimuth_deg, delta_elevation_deg = previous_command_deg
    frame = np.array([np.sin(azimuth_rad), np.cos(azimuth_rad), elevation_deg / 80.0,
                      (measured_power_dbm + 85.0) / 25.0, power_change_db / 10.0,
                      delta_azimuth_deg / 6.0, delta_elevation_deg / 3.0], dtype=np.float32)
    return np.clip(frame, -1.0, 1.0)


def sensor(observation):
    """Antenna azimuth/elevation (deg) and clipped RSSI (dBm) from the newest frame."""
    values = np.asarray(observation, dtype=np.float32).ravel()
    if values.size not in (7, 28) or not np.isfinite(values).all():
        raise RuntimeError('Invalid sensor vector')
    frame = values[-7:]
    azimuth_deg = float(np.degrees(np.arctan2(float(frame[0]), float(frame[1]))) % 360.0)
    elevation_deg = float(80.0 * frame[2])
    measured_power_dbm = float(25.0 * frame[3] - 85.0)
    return np.array([azimuth_deg, elevation_deg], dtype=float), measured_power_dbm
