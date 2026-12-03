#!/usr/bin/env python3
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import json
import hashlib
import torch
ROOT=Path(__file__).resolve().parents[2];PKG=ROOT
sys.path.insert(0,str(PKG/'omnirisk'))
from policy.network import OmniRiskNetwork
from config.config import cfg
manifest=json.loads((PKG/'models/models.json').read_text())['checkpoint'];weight=PKG/manifest['path']
assert hashlib.sha256(weight.read_bytes()).hexdigest()==manifest['sha256']
torch.set_num_threads(1);torch.manual_seed(4)
net=OmniRiskNetwork().eval();net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
shape=(1,1,cfg['image_height'],cfg['image_width'])
depth=torch.rand(shape);mask=torch.zeros(shape);velocity=torch.zeros((1,3,*shape[2:]));obs=torch.randn((1,9,3,12))*.1
with torch.inference_mode():
    a=net(depth,mask,velocity,obs)
    b=net(depth,torch.ones_like(mask),torch.ones_like(velocity),obs)
    c=net(depth,mask,velocity,obs)
for x in a:assert torch.isfinite(x).all()
assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]),'dynamic channels altered static candidate generation'
assert not torch.equal(a[2],b[2]),'dynamic score ignored dynamic channels'
assert all(torch.equal(x,y) for x,y in zip(a,c))
assert a[0].shape==(1,9,3,12)
print('Checkpoint verified; 36 finite candidates; repeatability and static/dynamic separation passed.')
