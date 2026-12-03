"""Generate scoped flight-test overrides; never starts nodes or sends commands."""
from pathlib import Path
import importlib.util
import yaml


def write_overrides(root, output, recording):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    package = root / 'sunray_omnirisk_example'
    if not package.is_dir():
        package = root
    settings = dict(continuous_dodge_reference=False, dodge_hold_after=0.2,
                    dodge_stop_time=1.0, reference_tracking_limit=0.75,
                    reference_odom_timeout=0.15, auto_takeoff=False,
                    capture_preview=False, ctrl_topic='/uav1/omnirisk/reference',
                    goal_topic='/uav1/omnirisk/policy_goal')
    settings['execution_trajectory_time'] = 1.4
    settings['dodge_replan_interval'] = 0.2
    if recording:
        settings['network_capture_dir'] = str(output/'network')
    policy = dict(settings=settings, algorithm=dict(trajectory_refresh_timeout=0.3),
                  capture_network_enabled=bool(recording))
    overrides = {'omnirisk': policy}
    if recording:
        detector = yaml.safe_load((package/'config/detector.yaml').read_text())
        detector['dyn_obj'].update(publish_point_out=True, publish_frame_out=True, debug_publish=True)
        detector['dyn_obj']['tracker'].update(debug_track_lifecycle=True, debug_bbox_prior_rejects=True,
                                             debug_distance_rejects=True, debug_association_rejects=True,
                                             debug_print_detections=True)
        overrides.update(detector)
        for name in ('detector.yaml','policy.yaml'):
            (output/(name+'.original')).write_bytes((package/'config'/name).read_bytes())
    path = output/'flight-test-overrides.yaml'
    path.write_text(yaml.safe_dump(overrides, sort_keys=False))
    return path


def capture_topics(root):
    path = Path(root)/'tools/uav/record_throws.py'
    spec = importlib.util.spec_from_file_location('throw_capture_topics', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    # Flight uses the control bridge's real reference/goal topics, not preview.
    return [t for t in module.TOPICS if '/capture/' not in t]
