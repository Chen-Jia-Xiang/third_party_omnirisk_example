import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import rosbag
import rospy
from geometry_msgs.msg import PoseStamped
from m_detector.msg import TrackedObject, TrackedObjectArray
from nav_msgs.msg import Odometry
from sensor_msgs.msg import TimeReference
from std_msgs.msg import String
from sunray_msgs.msg import UAVControlCMD
from sunray_omnirisk.encounter_log import (COMMAND, ODOM, OMNI, POSE, RECEIPT, THREATS, TRACKS,
                                          EncounterLog, Positions, episodes, write_summary)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'omnirisk'))
from control_msg import PositionCommand


def stamp(ms):
    return rospy.Time(10, ms*1_000_000)


def put(bag, topic, msg, ms, caller='fixture', frame='local'):
    if hasattr(msg, 'header'):
        msg.header.stamp = stamp(ms)
        msg.header.frame_id = frame
    bag.write(topic, msg, stamp(ms), connection_header=dict(topic=topic, type=msg._type,
              md5sum=msg._md5sum, message_definition=msg._full_text, callerid=caller))


class EncounterTests(unittest.TestCase):
    def test_split_bags_join_controller_and_measured_closest_only(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with rosbag.Bag(str(root/'flight_0.bag'), 'w') as bag:
                put(bag, THREATS, String(json.dumps(dict(stamp_ns=stamp(95).to_nsec(), targets=[dict(track_uid=7)]))), 95)
                for ms in (100, 110, 120, 210):
                    put(bag, OMNI+'reference', PositionCommand(trajectory_flag=int(ms < 210)), ms)
                for ms in (110, 120):
                    put(bag, COMMAND, UAVControlCMD(cmd_source=UAVControlCMD.PLANNING,
                        control_cmd=UAVControlCMD.MOVE_TRAJECTORY), ms, OMNI+'control_bridge')
                for ms, offset in [(100, 0.), (120, 2.), (140, 4.), (160, 6.), (180, 8.)]:
                    odom = Odometry(); odom.pose.pose.position.x = offset
                    put(bag, ODOM, odom, ms)
            with rosbag.Bag(str(root/'flight_1.bag'), 'w') as bag:
                for ms in (100, 110, 120):
                    put(bag, RECEIPT, TimeReference(time_ref=stamp(ms), source='planning_trajectory_setpoint'),
                        ms+3, '/uav1/sunray_uav_control_node')
                for ms in range(110, 201, 10):
                    pose = PoseStamped(); pose.pose.position.y = .03 if ms >= 140 else 0.
                    put(bag, POSE, pose, ms, frame='world')
                for ms, uid, matched, confirmed, frame, offset in [
                        (110, 7, True, True, 'local', 2.), (130, 7, True, True, 'local', 3.5),
                        (131, 7, False, True, 'local', 3.1), (132, 7, True, False, 'local', 3.2),
                        (133, 3, True, True, 'local', 3.3), (134, 7, True, True, 'world', 3.4),
                        (150, 7, True, True, 'local', 7.), (185, 7, True, True, 'local', 8.)]:
                    track = TrackedObject(track_uid=uid, matched=matched, confirmed=confirmed)
                    track.position.x = offset
                    put(bag, TRACKS, TrackedObjectArray(tracks=[track]), ms, frame=frame)
            write_summary(root)
            event, = json.loads((root/'encounters.json').read_text())['events']
            self.assertEqual(event['controller_setpoint_ns'], stamp(113).to_nsec())
            self.assertEqual(event['consumed_reference_ns'], stamp(110).to_nsec())
            self.assertEqual(event['mocap_motion_ns'], stamp(140).to_nsec())
            self.assertEqual(event['matched_range_samples'], 3)
            self.assertEqual(event['closest_observation'], dict(center_distance_m=.5, stamp_ns=stamp(130).to_nsec(),
                                                                track_uid=7, frame='local', bracketed=True))
            (root/'flight_2.bag.active').touch()
            with self.assertRaises(ValueError):
                write_summary(root)

    def test_only_ready_from_real_bridge_with_controller_receipt_counts(self):
        with TemporaryDirectory() as temp:
            path = str(Path(temp)/'flight_0.bag')
            with rosbag.Bag(path, 'w') as bag:
                for topic in (OMNI+'reference', OMNI+'capture/reference'):
                    put(bag, topic, PositionCommand(trajectory_flag=1), 100)
                put(bag, COMMAND, UAVControlCMD(cmd_source=UAVControlCMD.PLANNING,
                    control_cmd=UAVControlCMD.MOVE_TRAJECTORY), 100, '/other')
                put(bag, RECEIPT, TimeReference(time_ref=stamp(100), source='planning_trajectory_setpoint'),
                    105, '/uav1/sunray_uav_control_node')
            for preview in (False, True):
                with rosbag.Bag(path) as bag:
                    evidence = EncounterLog(preview); evidence.read(bag)
                if preview:
                    evidence.commands.add(stamp(100).to_nsec())
                event, = evidence.summarize()['events']
                for key in ('controller_setpoint_ns', 'closest_observation', 'mocap_motion_ns'):
                    self.assertIsNone(event[key])

    def test_gaps_goal_changes_and_motion_spikes(self):
        refs = [(stamp(ms).to_nsec(), goal, ready) for ms, goal, ready in
                [(10, 1, True), (20, 2, True), (240, 2, True), (260, 2, False)]]
        self.assertEqual([end for _, end in episodes(refs)], [stamp(ms).to_nsec() for ms in (20, 20, 260)])
        positions = Positions([(stamp(ms).to_nsec(), (offset, 0., 0.)) for ms, offset in
                               [(10, 0.), (20, .05), (30, 0.), (100, .05), (130, .05), (160, .05)]])
        self.assertIsNone(positions.at(stamp(55).to_nsec()))
        self.assertIsNone(positions.motion(stamp(10).to_nsec(), stamp(160).to_nsec()))
