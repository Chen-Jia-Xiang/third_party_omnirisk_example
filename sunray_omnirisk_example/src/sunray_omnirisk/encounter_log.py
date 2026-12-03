"""Post-flight evidence from finalized bags; all timestamps are integer ROS ns."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path


OMNI = '/uav1/omnirisk/'
CONTROL = '/uav1/sunray/uav_control/'
ODOM = OMNI + 'input/odom'
POSE = '/uav1/vrpn_client/pose'
TRACKS = OMNI + 'perception/tracks'
THREATS = OMNI + 'threat_tracks'
COMMAND = CONTROL + 'control_cmd'
RECEIPT = CONTROL + 'trajectory_consumed'
MAX_POSE_GAP = 50_000_000
MAX_REF_GAP = 200_000_000
PASS_TAIL = 500_000_000
MOTION_METRES = .02
MOTION_DWELL = 50_000_000


def xyz(point):
    return point.x, point.y, point.z


class Positions:
    def __init__(self, rows):
        self.samples = dict(rows)
        self.times = sorted(self.samples)

    def at(self, stamp):
        idx = bisect_left(self.times, stamp)
        if idx < len(self.times) and self.times[idx] == stamp:
            return self.samples[stamp]
        if not 0 < idx < len(self.times):
            return None
        before, after = self.times[idx-1:idx+1]
        if after - before > MAX_POSE_GAP:
            return None
        ratio = (stamp-before) / (after-before)
        return tuple(left + ratio*(right-left) for left, right in
                     zip(self.samples[before], self.samples[after]))

    def motion(self, start, stop):
        base = self.at(start)
        if base is None:
            return None
        onset, previous = None, start
        for stamp in self.times[bisect_right(self.times, start):bisect_right(self.times, stop)]:
            if stamp-previous > MAX_POSE_GAP:
                return None
            previous = stamp
            if math.dist(base[:2], self.samples[stamp][:2]) < MOTION_METRES:
                onset = None
            elif onset is None:
                onset = stamp
            elif stamp-onset >= MOTION_DWELL:
                return onset
        return None


def episodes(references):
    active = []
    for stamp, goal, ready in sorted(references):
        if active:
            last_stamp, old_goal = active[-1]
            gap = stamp-last_stamp > MAX_REF_GAP
            if gap or goal != old_goal or not ready:
                yield active, last_stamp if gap else stamp
                active = []
        if ready:
            active.append((stamp, goal))
    if active:
        yield active, active[-1][0]


class EncounterLog:
    def __init__(self, preview=False):
        self.preview = preview
        self.reference = OMNI + ('capture/reference' if preview else 'reference')
        self.references = []
        self.commands = set()
        self.receipts = {}
        self.threats = {}
        self.tracks = defaultdict(list)
        self.odometry = defaultdict(list)
        self.mocap = defaultdict(list)

    def read(self, bag):
        topics = [self.reference, COMMAND, RECEIPT, POSE, ODOM, TRACKS, THREATS]
        for topic, msg, _, header in bag.read_messages(topics=topics, return_connection_header=True):
            if topic == THREATS:
                report = json.loads(msg.data)
                self.threats[report['stamp_ns']] = {item['track_uid'] for item in report['targets']}
                continue
            stamp = msg.header.stamp.to_nsec()
            if stamp <= 0:
                continue
            caller = header.get('callerid')
            if isinstance(caller, bytes):
                caller = caller.decode()
            if topic == self.reference:
                self.references.append((stamp, msg.trajectory_id, msg.trajectory_flag == msg.TRAJECTORY_STATUS_READY))
            elif topic == COMMAND and caller == OMNI + 'control_bridge':
                if msg.cmd_source == msg.PLANNING and msg.control_cmd == msg.MOVE_TRAJECTORY:
                    self.commands.add(stamp)
            elif topic == RECEIPT and caller == '/uav1/sunray_uav_control_node':
                source = msg.time_ref.to_nsec()
                if msg.source == 'planning_trajectory_setpoint' and 0 < source <= stamp:
                    self.receipts[source] = min(stamp, self.receipts.get(source, stamp))
            elif topic == TRACKS and msg.header.frame_id:
                for track in msg.tracks:
                    point = xyz(track.position)
                    if track.confirmed and track.matched and all(map(math.isfinite, point)):
                        self.tracks[track.track_uid].append((stamp, msg.header.frame_id, point))
            elif topic in (POSE, ODOM) and msg.header.frame_id:
                positions = self.mocap if topic == POSE else self.odometry
                point = xyz(msg.pose.position if topic == POSE else msg.pose.pose.position)
                if all(map(math.isfinite, point)):
                    positions[msg.header.frame_id].append((stamp, point))

    def summarize(self):
        odoms = {frame: Positions(rows) for frame, rows in self.odometry.items()}
        poses = [Positions(rows) for rows in self.mocap.values()]
        times = sorted(self.threats)
        windows = []
        for refs, stop in episodes(self.references):
            start = refs[0][0]
            idx = bisect_right(times, start)-1
            lower = times[idx] if idx >= 0 and start-times[idx] <= MAX_REF_GAP and self.threats[times[idx]] else start
            if windows and lower < windows[-1][1]:
                lower = start
            windows.append((refs, stop, lower))
        events = []
        for index, (refs, stop, lower) in enumerate(windows):
            start, goal = refs[0]
            ids = set()
            for stamp in times[bisect_left(times, lower):bisect_right(times, stop)]:
                ids.update(self.threats[stamp])
            upper = stop + PASS_TAIL
            if index+1 < len(windows):
                upper = min(upper, windows[index+1][2]-1)
            outputs = [(self.receipts[stamp], stamp) for stamp, _ in refs
                       if not self.preview and stamp in self.commands and stamp in self.receipts]
            output, source = min(outputs) if outputs else (None, None)
            motion = poses[0].motion(output, stop) if output is not None and len(poses) == 1 else None
            ranges = []
            for uid in sorted(ids):
                for stamp, frame, point in self.tracks.get(uid, ()):
                    if lower <= stamp <= upper and frame in odoms:
                        origin = odoms[frame].at(stamp)
                        if origin is not None:
                            ranges.append((math.dist(point, origin), stamp, uid, frame))
            closest = None
            if ranges:
                distance, stamp, uid, frame = min(ranges)
                neighbours = [when-stamp for _, when, track, axes in ranges if (track, axes) == (uid, frame)]
                closest = dict(center_distance_m=distance, stamp_ns=stamp, track_uid=uid, frame=frame,
                               bracketed=any(-150_000_000 <= dt < 0 for dt in neighbours) and
                                         any(0 < dt <= 150_000_000 for dt in neighbours))
            events.append(dict(event=index+1, goal_id=goal, first_ready_ns=start, ready_end_ns=stop,
                               controller_setpoint_ns=output, consumed_reference_ns=source,
                               mocap_motion_ns=motion, threat_uids=sorted(ids), matched_range_samples=len(ranges),
                               range_window_ns=[lower, upper], closest_observation=closest))
        return dict(schema_version=1, preview=self.preview, events=events)


def write_summary(directory, preview=False):
    import rosbag
    directory = Path(directory)
    if any(directory.glob('flight*.bag.active')):
        raise ValueError('录包未封口，未生成交会摘要')
    paths = sorted(directory.glob('flight*.bag'))
    if not paths:
        raise ValueError('未找到已封口的飞行 bag')
    evidence = EncounterLog(preview)
    for path in paths:
        with rosbag.Bag(str(path)) as bag:
            evidence.read(bag)
    output = directory/'encounters.json'
    temporary = output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(evidence.summarize(), indent=2, allow_nan=False)+'\n')
    temporary.replace(output)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    write_summary(args.directory, args.preview)
