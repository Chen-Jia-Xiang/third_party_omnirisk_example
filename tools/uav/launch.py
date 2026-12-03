#!/usr/bin/env python3
"""Load portable hardware calibration, or explicitly run an uncalibrated diagnostic."""
import argparse
import math
import os
from pathlib import Path
import yaml


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--profile',help='YAML hardware profile with calibrated extrinsics')
    group.add_argument('--diagnostic',action='store_true',help='uncalibrated zero-extrinsic diagnostic; control is forbidden')
    p.add_argument('ros_args',nargs='*',help='ROS launch arguments, e.g. flight_mode:=dodge')
    a=p.parse_args(argv)
    params={}
    calibrated=False
    if a.profile:
        profile=yaml.safe_load(Path(a.profile).read_text())
        if not isinstance(profile,dict):p.error('profile must be a mapping')
        calibrated=profile.get('extrinsics_calibrated') is True
        params=profile.get('launch',{})
        if not isinstance(params,dict):p.error('profile launch must be a mapping')
        params=dict(params)
    for item in a.ros_args:
        if ':=' not in item:p.error('expected name:=value: '+item)
        key,value=item.split(':=',1)
        if key in ('sensor_offset','sensor_rotation_deg'):
            calibrated=False  # Overridden extrinsics are no longer those verified in the profile.
        params[key]=yaml.safe_load(value)
    if a.diagnostic:
        if params.get('enable_control',False) not in (False,0):p.error('diagnostic cannot enable control')
        params.update(sensor_offset=[0,0,0],sensor_rotation_deg=[0,0,0],enable_control=False)
        print('UNCALIBRATED DIAGNOSTIC: identity extrinsics, control disabled; not a flight acceptance test.',flush=True)
    for key in ('sensor_offset','sensor_rotation_deg'):
        value=params.get(key)
        if not isinstance(value,list) or len(value)!=3 or not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in value):
            p.error(key+' requires three finite calibrated values; use --profile or explicit arguments, or --diagnostic for data-flow only')
    if params.get('enable_control',False) not in (False,0):
        if not calibrated:p.error('control requires --profile with extrinsics_calibrated: true and no extrinsic overrides')
    root=Path(__file__).resolve().parents[2]
    params['python_executable']=os.environ.get('OMNIRISK_PYTHON', str(root/'.venv-omnirisk/bin/python'))
    def value_string(v):
        if isinstance(v,bool):return str(v).lower()
        if isinstance(v,list):return str(v)
        return str(v)
    return ['roslaunch','sunray_omnirisk_example','hardware.launch']+[k+':='+value_string(v) for k,v in params.items()]


if __name__=='__main__':
    command=arguments()
    os.execvp(command[0],command)
