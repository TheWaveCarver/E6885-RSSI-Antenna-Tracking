"""Check that antenna_tracking/ matches the original experiment code.

Loads the relevant functions and classes from the archived original scripts and compares
actions, rewards, observations and full episodes. Needs only numpy; no
gymnasium, model weights or original trajectory arrays.
"""
from pathlib import Path
import ast
import numpy as np
from antenna_tracking.configuration import ACTION_COMMANDS_DEG
from antenna_tracking.geometry import motor_endpoint, target_angles
from antenna_tracking.observations import observation_frame
from antenna_tracking.radio import received_power
from antenna_tracking.rewards import alignment_reward, rssi_reward
from antenna_tracking.controllers import MatchedRecoveryProbeController
from antenna_tracking.simulation import AntennaPlayback, evaluate_trajectory
from original_scripts import read_source

CODE = Path(__file__).resolve().parent


def source_definitions(script_name, names, namespace):
    """Load only the named definitions from an original script, skipping its ML imports."""
    parsed = ast.parse(read_source(script_name))
    selected = [node for node in parsed.body if (
        isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
        or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in names for target in node.targets))]
    exec(compile(ast.Module(body=selected, type_ignores=[]), script_name, 'exec'), namespace)


def main():
    namespace = {'np': np}
    source_definitions('action_table_source', {'action_map', 'MULTISCALE_ACTIONS'}, namespace)
    assert np.array_equal(ACTION_COMMANDS_DEG, namespace['MULTISCALE_ACTIONS'])
    source_definitions('antenna_model_source', {'TrackingAntenna'}, namespace)
    source_definitions('rssi_model_source', {'RSSIModel'}, namespace)
    source_definitions('playback_source', {'FrozenXYZPlaybackTarget'}, namespace)
    source_definitions('sensor_helpers_source', {'sensor', 'wrapped_delta'}, namespace)
    source_definitions('probe_controller_source', {'PROBE_RULE', 'probe_size', 'action_for_axis', 'MultiscaleProbeAndSelect25'}, namespace)
    source_definitions('recovery_source', {'LOSS_TRIGGER_DBM', 'LOSS_CONSECUTIVE', 'RECOVERY_EXIT_DBM', 'SEARCH_AZ_STEP_DEG', 'SEARCH_ELEVATION_OFFSETS_DEG', 'ELEVATION_BAND_DECISIONS', 'choose_sweep_action', 'RSSIFloorReacquisition25'}, namespace)
    source_definitions('matched_recovery_source', {'_ProbePredictAdapter', 'MatchedRecoveryProbe25'}, namespace)
    source_definitions('alignment_reward_source', {'LOCK_THRESHOLD_DEG','FINE_WIDTH_DEG','COARSE_WIDTH_DEG','FINE_WEIGHT','COARSE_WEIGHT','LOCK_BONUS','MOVE_PENALTY','lock_reward'}, namespace)
    source_definitions('rssi_reward_source', {'TAU_DB','CENTER_DBM','signal_components'}, namespace)
    # Load the original seven-feature observation function on its own.
    tree = ast.parse(read_source('observation_source'))
    original_class = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='AntennaRLEnv')
    observation_method = next(node for node in original_class.body if isinstance(node,ast.FunctionDef) and node.name=='_get_observation')
    exec(compile(ast.Module(body=[observation_method], type_ignores=[]), 'legacy_observation', 'exec'),namespace)
    from types import SimpleNamespace
    rng = np.random.default_rng(902026)
    for action_id in range(25):
        for elevation in (-5.0, 0.0, 79.5, 80.0):
            antenna = namespace['TrackingAntenna'](); antenna.azimuth=359.0; antenna.elevation=elevation
            command = ACTION_COMMANDS_DEG[action_id]
            for _ in range(30): antenna.move((359.0+command[0])%360, elevation+command[1], 0.1)
            np.testing.assert_allclose(motor_endpoint(359.0,elevation,action_id), [antenna.azimuth,antenna.elevation],rtol=0,atol=1e-10)
            for error in (0, 2.9, 3, 3.01, 20, 180):
                np.testing.assert_allclose(alignment_reward(error,command), namespace['lock_reward'](error,command), atol=1e-14)
            for power in (-130.,-110.,-85.,-60.,-45.):
                smooth = namespace['signal_components'](power)[1]
                np.testing.assert_allclose(rssi_reward(power,command),smooth-.01*(abs(command[0])+abs(command[1])/.5),atol=1e-14)
    print('PASS: 25 action identities; 100 motor cases; 600 alignment reward cases; 500 RSSI reward cases')
    # Run whole episodes with both implementations and compare every decision.
    files = sorted((CODE.parent/'data'/'representative_replays').glob('*.npz'))
    assert len(files)==42
    decision_count=0
    for path_index,path in enumerate(files):
        with np.load(path,allow_pickle=False) as payload: xyz=payload['xyz']
        seed=7000+path_index
        playback=AntennaPlayback(xyz); observed=playback.reset(seed)
        reference_reset=np.random.default_rng(seed)
        target=namespace['FrozenXYZPlaybackTarget'](xyz)
        target_az,target_el,distance=target.get_tracking_angles()
        np.testing.assert_array_equal(target_angles(xyz[0]), (target_az,target_el,distance))
        antenna=namespace['TrackingAntenna'](); antenna.azimuth=(target_az+reference_reset.uniform(-2,2))%360; antenna.elevation=float(np.clip(target_el+reference_reset.uniform(-1.5,1.5),-5,80))
        rf=namespace['RSSIModel']();rf.rng=np.random.default_rng(int(reference_reset.integers(0,2**31-1)))
        previous_power,_,_=rf.calculate(antenna.azimuth,antenna.elevation,target_az,target_el,distance)
        def reference_frame(power,delta,command):
            state=SimpleNamespace(antenna=antenna,last_movement=command)
            frame=namespace['_get_observation'](state,power,delta).copy()
            frame[5]=float(np.clip(command[0]/6.,-1.,1.));frame[6]=float(np.clip(command[1]/3.,-1.,1.))
            return frame
        reference_history=np.tile(reference_frame(previous_power,0,np.zeros(2)),4)
        np.testing.assert_array_equal(observed,reference_history)
        controller=MatchedRecoveryProbeController(); reference_controller=namespace['MatchedRecoveryProbe25']()
        for decision_index in range(300):
            action_id=controller.act(observed); assert action_id==reference_controller.act(reference_history)
            command=ACTION_COMMANDS_DEG[action_id]
            antenna.azimuth=(antenna.azimuth+command[0])%360.;antenna.elevation=float(np.clip(antenna.elevation+command[1],-5.,80.))
            target.index+=30;target.position=target.xyz[target.index].copy()
            target_az,target_el,distance=target.get_tracking_angles()
            power,ideal,error=rf.calculate(antenna.azimuth,antenna.elevation,target_az,target_el,distance)
            frame=reference_frame(power,power-previous_power,command);previous_power=power
            reference_history=np.concatenate([reference_history[7:],frame])
            observed,reward,metrics=playback.advance(action_id)
            np.testing.assert_array_equal(observed,reference_history)
            np.testing.assert_allclose([metrics['measured_rssi_dbm'],metrics['ideal_rssi_dbm'],metrics['pointing_error_deg']], [power,ideal,error],rtol=0,atol=1e-12)
            np.testing.assert_allclose(reward,namespace['lock_reward'](error,command),rtol=0,atol=1e-14)
            decision_count+=1
        assert controller.search_actions==reference_controller.search_actions and controller.activations==reference_controller.activations
    # Synthetic observations that enter and leave the RSSI floor repeatedly.
    controller=MatchedRecoveryProbeController();reference_controller=namespace['MatchedRecoveryProbe25']()
    for index in range(600):
        power=(-110 if index%30<20 else -95)
        frame=observation_frame(float(index%360),float(index%80),power,0,(0,0))
        history=np.tile(frame,4)
        assert controller.act(history)==reference_controller.act(history)
    assert controller.activations==reference_controller.activations>0
    print(f'PASS: {len(files)} representative replays; {decision_count:,} matched endpoint decisions; 600 recovery stress observations')
    print('Reference implementation parity PASS (not a rerun of original DQN checkpoints)')

if __name__=='__main__': main()
