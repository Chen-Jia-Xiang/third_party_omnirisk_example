#!/usr/bin/env python3
"""Locate the vendored inference code without a user-specific path."""
import os
import runpy
import sys
from pathlib import Path
import rospkg
package = Path(rospkg.RosPack().get_path('sunray_omnirisk_example'))
core = package.parent / 'omnirisk'
if not core.is_dir():
    core = package / 'omnirisk'
sys.path.insert(0, str(core))
runpy.run_path(str(core / 'omnirisk_node.py'), run_name='__main__')
