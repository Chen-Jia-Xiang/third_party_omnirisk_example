#!/usr/bin/env python3
"""Prepare a verified local checkpoint; downloads are explicit and never happen on launch."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
ROOT=Path(__file__).resolve().parents[2]
PKG=ROOT
p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group();g.add_argument('--weights',type=Path);g.add_argument('--download',action='store_true');a=p.parse_args()
m=json.loads((PKG/'models/models.json').read_text())['checkpoint'];dest=PKG/m['path']
if a.weights or a.download:
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.partial')
    try:
        if a.weights:shutil.copyfile(a.weights,tmp)
        else:urllib.request.urlretrieve(m['url'],tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=m['sha256']:raise SystemExit('checkpoint SHA-256 mismatch')
        tmp.replace(dest)
    finally:
        if tmp.exists():tmp.unlink()
if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest()!=m['sha256']:raise SystemExit('model missing/mismatched; provide --weights or --download')
import torch,cv2,scipy,yaml
print(json.dumps({'checkpoint':str(dest),'sha256':m['sha256'],'torch':torch.__version__,'cuda':torch.cuda.is_available()},indent=2))
