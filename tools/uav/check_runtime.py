#!/usr/bin/env python3
"""Offline CUDA model smoke test; publishes no ROS messages."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
root = Path(__file__).resolve().parents[2]
pkg = root
sys.path.insert(0, str(pkg/'omnirisk'))
from policy.network import OmniRiskNetwork
from config.config import cfg
manifest = json.loads((pkg/'models/models.json').read_text())['checkpoint']
weight = pkg/manifest['path']
assert hashlib.sha256(weight.read_bytes()).hexdigest() == manifest['sha256']
assert torch.cuda.is_available(), 'Jetson CUDA is unavailable'
torch.set_num_threads(1)
net = OmniRiskNetwork().eval().cuda()
net.load_state_dict(torch.load(weight, map_location='cuda', weights_only=True))
shape = (1, 1, cfg['image_height'], cfg['image_width'])
x = (torch.ones(shape, device='cuda'), torch.zeros(shape, device='cuda'),
     torch.zeros((1,3,*shape[2:]), device='cuda'), torch.zeros((1,9,3,12), device='cuda'))
times=[]
with torch.inference_mode():
    for i in range(30):
        torch.cuda.synchronize(); started=time.perf_counter()
        result=net(*x)
        torch.cuda.synchronize()
        if i>=5: times.append((time.perf_counter()-started)*1000)
    assert all(torch.isfinite(t).all().item() for t in result)
print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(0), model_sha256=manifest['sha256'],
    output_shapes=[list(t.shape) for t in result],
    inference_ms_p50_p95=np.percentile(times,[50,95]).tolist(), passed=True),indent=2))
