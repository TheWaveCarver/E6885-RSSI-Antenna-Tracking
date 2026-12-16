"""Target angles, motor endpoints and angle wrapping."""
import numpy as np
from .configuration import ELEVATION_MIN_DEG, ELEVATION_MAX_DEG, ACTION_COMMANDS_DEG


def target_angles(position_xyz_m):
    """Azimuth (deg, from +x toward +y), elevation (deg) and slant range (m) of a target."""
    x_m, y_m, z_m = position_xyz_m
    azimuth_deg = float(np.degrees(np.arctan2(y_m, x_m)) % 360.0)
    elevation_deg = float(np.degrees(np.arctan2(z_m, np.hypot(x_m, y_m))))
    range_m = float(np.linalg.norm(position_xyz_m))
    return azimuth_deg, elevation_deg, range_m


def motor_endpoint(azimuth_deg, elevation_deg, action_id):
    """Pointing after one command.

    Every command fits inside one 3 s decision at the slew limits, so the
    endpoint is the start plus the command, with elevation clipped to limits.
    """
    if not isinstance(action_id, (int, np.integer)) or not 0 <= action_id < 25:
        raise ValueError('Expected integer action ID 0 through 24')
    delta_azimuth_deg, delta_elevation_deg = ACTION_COMMANDS_DEG[action_id]
    return ((azimuth_deg + delta_azimuth_deg) % 360.0,
            float(np.clip(elevation_deg + delta_elevation_deg,
                          ELEVATION_MIN_DEG, ELEVATION_MAX_DEG)))


def wrapped_delta(desired_deg, actual_deg):
    """Signed difference desired - actual in degrees, wrapped to [-180, 180)."""
    return (float(desired_deg) - float(actual_deg) + 180.0) % 360.0 - 180.0
