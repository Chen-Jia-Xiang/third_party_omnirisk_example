import os
from pathlib import Path
import shlex


def resolve_policy_resources(node, capture):
    root = Path(__file__).resolve().parents[2]
    package = root/'sunray_omnirisk_example' if (root/'sunray_omnirisk_example').is_dir() else root
    for param in node.findall('rosparam[@file]'):
        original = Path(param.get('file'))
        if original.name == 'policy.yaml':
            snapshot = capture/'policy.yaml.original'
            param.set('file', str(snapshot if snapshot.is_file() else package/'config/policy.yaml'))
    arguments = shlex.split(node.get('args', ''))
    if '--weight_path' in arguments:
        index = arguments.index('--weight_path') + 1
        stored = Path(arguments[index])
        if not stored.is_file() and stored.name == 'omnirisk_trt.pth':
            arguments[index] = str(root/'models/tensorrt'/stored.name)
            node.set('args', shlex.join(arguments))
    interpreter = os.environ.get('OMNIRISK_PYTHON')
    if interpreter or not Path(node.get('launch-prefix', '')).is_file():
        node.set('launch-prefix', shlex.quote(interpreter or str(root/'.venv-omnirisk/bin/python')))
