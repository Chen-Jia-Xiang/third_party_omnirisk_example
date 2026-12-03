#!/usr/bin/env python3
"""Validate a locally built TensorRT engine against the deployed PyTorch checkpoint."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys, json, hashlib, time
from pathlib import Path
import numpy as np
import torch
import tensorrt
from torch2trt import TRTModule
root=Path(__file__).resolve().parents[2]
pkg=root
sys.path.insert(0,str(pkg/'omnirisk'))
from policy.network import OmniRiskNetwork
from config.config import cfg
from inference_inputs import forward_with_contiguous_inputs as forward
manifest=json.loads((pkg/'models/models.json').read_text())['checkpoint']
weight=pkg/manifest['path']; engine=Path(sys.argv[1]) if len(sys.argv)>1 else pkg/'models/tensorrt/omnirisk_trt.pth'
assert hashlib.sha256(weight.read_bytes()).hexdigest()==manifest['sha256']
torch.set_num_threads(1); torch.manual_seed(42)
reference=OmniRiskNetwork().cuda().eval()
reference.load_state_dict(torch.load(weight,map_location='cuda',weights_only=True))
trt=TRTModule(); trt.load_state_dict(torch.load(engine))
shape=(1,1,cfg['image_height'],cfg['image_width'])
errors=[]; maxima=[]; agreement=0; times=[[],[]]
with torch.inference_mode():
    for i in range(40):
        depth=torch.rand(shape,device='cuda')
        mask=(torch.rand(shape,device='cuda')<(.0 if i==0 else .15)).float()
        velocity=torch.randn((1,3,*shape[2:]),device='cuda')*mask
        obs=torch.randn((1,9,cfg['vertical_num'],cfg['horizon_num']),device='cuda')*.1
        inputs=(depth,mask,velocity,obs)
        if i%2: inputs=tuple(t.transpose(-1,-2).contiguous().transpose(-1,-2) for t in inputs)
        outputs=[]
        for j,net in enumerate((reference,trt)):
            torch.cuda.synchronize(); start=time.perf_counter()
            result=forward(net,*inputs); torch.cuda.synchronize()
            if i>=5: times[j].append((time.perf_counter()-start)*1000)
            assert all(torch.isfinite(t).all() for t in result)
            outputs.append(tuple(t.clone() for t in result))
        a,b=outputs
        errors.append([(x-y).abs().mean().item() for x,y in zip(a,b)])
        maxima.append([(x-y).abs().max().item() for x,y in zip(a,b)])
        agreement+=int((a[1]+10*a[2]).argmin()==(b[1]+10*b[2]).argmin())
    unchanged=forward(trt,depth,torch.zeros_like(mask),torch.zeros_like(velocity),obs)
    static_error=max((b[k]-unchanged[k]).abs().max().item() for k in (0,1))
    dynamic_change=(b[2]-unchanged[2]).abs().max().item()
report=dict(torch=torch.__version__,tensorrt=tensorrt.__version__,gpu=torch.cuda.get_device_name(0),
    checkpoint_sha256=manifest['sha256'],engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(),
    samples=40,max_sample_mae=np.max(errors,axis=0).tolist(),max_absolute_error=np.max(maxima,axis=0).tolist(),
    best_candidate_agreement=agreement/40,static_mask_error=static_error,dynamic_input_effect=dynamic_change,
    torch_ms_p50_p95=np.percentile(times[0],[50,95]).tolist(),trt_ms_p50_p95=np.percentile(times[1],[50,95]).tolist())
report['passed']=bool(np.max(errors)<=.1 and static_error<=1e-6 and dynamic_change>1e-6)
print(json.dumps(report,indent=2))
report_dir = Path(os.environ.get('OMNIRISK_LOG_DIR', root/'logs')).expanduser().resolve()/'real_uav'/time.strftime('%Y%m%d-%H%M%S-tensorrt')
report_dir.mkdir(parents=True,exist_ok=True)
(report_dir/'tensorrt-validation.json').write_text(json.dumps(report,indent=2))
if not report['passed']:raise SystemExit(1)
