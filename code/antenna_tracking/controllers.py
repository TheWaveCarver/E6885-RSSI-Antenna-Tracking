"""Classical probe-and-select controller and the shared loss-of-signal recovery rule.

The logic matches the original experiment scripts; test_reference_implementation.py
checks that both give the same actions.
"""
from __future__ import annotations
import numpy as np
from .configuration import ACTION_COMMANDS_DEG
from .geometry import wrapped_delta
from .observations import sensor


PROBE_RULE = ((-82.0, 6.0, 3.0), (-72.0, 3.0, 1.5), (float('inf'), 1.0, 0.5))

def probe_size(measured_rssi_dbm):
    for upper, azimuth_step_deg, elevation_step_deg in PROBE_RULE:
        if measured_rssi_dbm < upper:
            return (float(azimuth_step_deg), float(elevation_step_deg))
    raise AssertionError('Bad probe rule')

def action_for_axis(axis, command_deg):
    """Closest single-axis action to command_deg (axis 0 = azimuth, 1 = elevation)."""
    if axis not in (0, 1):
        raise ValueError('Axis must be az or el')
    command_array = np.asarray(ACTION_COMMANDS_DEG, dtype=np.float64)
    axis_action_ids = [index for index, row in enumerate(command_array) if abs(row[1 - axis]) < 1e-10]
    return int(min(axis_action_ids, key=lambda index: (abs(command_deg - command_array[index, axis]), abs(command_array[index, axis]), index)))

class ProbeAndSelectController:
    """Probe one axis at a time and move to the strongest reading.

    1) Read RSSI at the current center and pick the probe size from signal level.
    2) Step +size and read RSSI.
    3) Step back through the center to -size and read RSSI.
    4) Move to whichever of center, +size or -size read strongest.
    5) Switch axis and repeat. Each step uses one 3 s decision.

    The readings are taken at different times, so a moving target can bias them.
    """
    name = 'Multiscale Probe-and-Select (25 actions)'

    def __init__(self):
        self.axis = 0
        self.phase = 0
        self.samples = []
        self.origin = None
        self.desired = None
        self.radius = None
        self.actions = []
        self.probes_started = 0
        self.probes_completed = 0

    def _start(self, pointing_deg, measured_power_dbm):
        self.origin = pointing_deg.copy()
        self.radius = probe_size(measured_power_dbm)[self.axis]
        self.samples = [(pointing_deg.copy(), float(measured_power_dbm))]
        self.phase = 1
        self.probes_started += 1
        return action_for_axis(self.axis, self.radius)

    def act(self, observation):
        pointing_deg, measured_power_dbm = sensor(observation)
        if self.phase == 0:
            action_id = self._start(pointing_deg, measured_power_dbm)
        elif self.phase == 1:
            self.samples.append((pointing_deg.copy(), float(measured_power_dbm)))
            self.phase = 2
            action_id = action_for_axis(self.axis, -self.radius)
        elif self.phase == 2:
            self.phase = 3
            action_id = action_for_axis(self.axis, -self.radius)
        elif self.phase == 3:
            self.samples.append((pointing_deg.copy(), float(measured_power_dbm)))
            self.desired = max(self.samples, key=lambda sample: sample[1])[0]
            self.phase = 4
            delta = wrapped_delta(self.desired[0], pointing_deg[0]) if self.axis == 0 else self.desired[1] - pointing_deg[1]
            action_id = action_for_axis(self.axis, delta)
        elif self.phase == 4:
            delta = wrapped_delta(self.desired[0], pointing_deg[0]) if self.axis == 0 else self.desired[1] - pointing_deg[1]
            if abs(delta) <= (0.51 if self.axis == 0 else 0.26):
                self.probes_completed += 1
                self.axis = 1 - self.axis
                self.phase = 0
                action_id = self._start(pointing_deg, measured_power_dbm)
            else:
                action_id = action_for_axis(self.axis, delta)
        else:
            raise RuntimeError('Invalid RSSI probe state')
        if not 0 <= action_id < 25:
            raise RuntimeError('Out-of-range 25-action command')
        self.actions.append(action_id)
        return action_id

LOSS_TRIGGER_DBM = -109.99
LOSS_CONSECUTIVE = 2
RECOVERY_EXIT_DBM = -106.0
SEARCH_AZ_STEP_DEG = 6.0
SEARCH_ELEVATION_OFFSETS_DEG = (0, 3, -3, 6, -6, 9, -9, 12, -12)
ELEVATION_BAND_DECISIONS = 12

def choose_sweep_action(pointing_deg, anchor_elevation_deg, search_decision):
    """Search pattern used after loss of signal.

    Azimuth advances 6 deg per decision. Elevation steps through bands around
    the last good elevation (0, +3, -3, +6, ... deg), at most 3 deg per
    decision, and the pattern repeats after the last band.
    """
    band = int(search_decision) // ELEVATION_BAND_DECISIONS % len(SEARCH_ELEVATION_OFFSETS_DEG)
    desired_elevation_deg = float(np.clip(anchor_elevation_deg + SEARCH_ELEVATION_OFFSETS_DEG[band], -5.0, 80.0))
    elevation_delta_deg = desired_elevation_deg - float(pointing_deg[1])
    choices = [int(index) for index, values in enumerate(ACTION_COMMANDS_DEG) if np.isclose(values[0], SEARCH_AZ_STEP_DEG, atol=1e-12)]
    if len(choices) != 3:
        raise RuntimeError('Expected three +6° azimuth actions')
    return min(choices, key=lambda index: (abs(elevation_delta_deg - ACTION_COMMANDS_DEG[index, 1]), abs(ACTION_COMMANDS_DEG[index, 1]), index))

class SignalFloorRecoveryController:
    """Wrap a policy with the loss-of-signal search.

    Two consecutive readings at the RSSI floor start the sweep, which runs
    until RSSI recovers to -106 dBm. Otherwise the wrapped policy chooses the
    action greedily.
    """

    def __init__(self, base_model):
        self.model = base_model
        self.low_count = 0
        self.searching = False
        self.search_step = 0
        self.last_good_elevation = None
        self.anchor_elevation = None
        self.activations = 0
        self.exits = 0
        self.search_actions = 0
        self.dqn_actions = 0
        self.last_mode = 'dqn'

    def act(self, observation):
        values = np.asarray(observation, dtype=np.float32).reshape(-1)
        if values.shape != (28,) or not np.isfinite(values).all():
            raise RuntimeError('Recovery policy requires only valid 28D observation')
        pointing_deg, measured_power_dbm = sensor(values)
        if self.last_good_elevation is None:
            self.last_good_elevation = float(pointing_deg[1])
        if measured_power_dbm >= RECOVERY_EXIT_DBM:
            self.last_good_elevation = float(pointing_deg[1])
            self.low_count = 0
            if self.searching:
                self.searching = False
                self.exits += 1
        elif measured_power_dbm <= LOSS_TRIGGER_DBM:
            self.low_count += 1
        else:
            self.low_count = 0
        if not self.searching and self.low_count >= LOSS_CONSECUTIVE:
            self.searching = True
            self.search_step = 0
            self.anchor_elevation = float(self.last_good_elevation)
            self.activations += 1
        if self.searching:
            action = choose_sweep_action(pointing_deg, self.anchor_elevation, self.search_step)
            self.search_step += 1
            self.search_actions += 1
            self.last_mode = 'search'
        else:
            action = int(np.asarray(self.model.predict(values, deterministic=True)[0]).item())
            self.dqn_actions += 1
            self.last_mode = 'dqn'
        if not 0 <= action < 25:
            raise RuntimeError('Invalid 25-action output')
        return action

class _ProbeModelAdapter:
    """Give the probe controller the same predict() interface as an SB3 model."""

    def __init__(self):
        self.probe = ProbeAndSelectController()
        self.reset_count = 0
        self.predictions = 0

    def reset_after_recovery(self):
        self.probe = ProbeAndSelectController()
        self.reset_count += 1

    def predict(self, observation, deterministic=True):
        if deterministic is not True:
            raise ValueError('The matched recovery probe is strictly deterministic')
        action = int(self.probe.act(observation))
        self.predictions += 1
        return (np.asarray([action], dtype=np.int64), None)

class MatchedRecoveryProbeController:
    """Probe-and-select with the same recovery rule as the DQN.

    The probe cycle restarts after each search. This comparator was added during
    the final (V6) development phase, after the earlier V5 test.
    """
    name = 'Probe25 + matched RSSI-floor recovery'

    def __init__(self):
        self.adapter = _ProbeModelAdapter()
        self.overlay = SignalFloorRecoveryController(self.adapter)

    def act(self, observation):
        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        if observation.shape != (28,) or not np.isfinite(observation).all():
            raise RuntimeError('Expected finite, measured 28D observation')
        _, measured_power_dbm = sensor(observation)
        if self.overlay.searching and measured_power_dbm >= RECOVERY_EXIT_DBM:
            self.adapter.reset_after_recovery()
        action = int(self.overlay.act(observation))
        if not 0 <= action < 25:
            raise RuntimeError('Probe recovery requested an invalid action')
        return action

    @property
    def activations(self):
        return self.overlay.activations

    @property
    def exits(self):
        return self.overlay.exits

    @property
    def search_actions(self):
        return self.overlay.search_actions

    @property
    def probe_actions(self):
        return self.overlay.dqn_actions

    @property
    def probe_cycle_resets(self):
        return self.adapter.reset_count

    @property
    def last_mode(self):
        return 'search' if self.overlay.searching else 'probe'
