"""Ring seam must survive the explicit forward used for TensorRT tracing."""
import sys
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'omnirisk'))
from policy.models.backbone import _CircularConv2d

class CircularConvTest(unittest.TestCase):
    def test_seam_and_reference(self):
        torch.manual_seed(7)
        for padding,stride in [(1,1),(2,2),(0,1)]:
            m=_CircularConv2d(2,3,3,padding=padding,stride=stride)
            x=torch.randn(1,2,9,13)
            expected=F.conv2d(F.pad(x,(padding,)*4,mode='circular'),m.weight,m.bias,stride)
            torch.testing.assert_close(m(x),expected,rtol=0,atol=0)
        m=_CircularConv2d(1,1,3,padding=1,bias=False)
        with torch.no_grad():m.weight.fill_(1)
        x=torch.zeros(1,1,5,7);x[0,0,2,0]=1
        self.assertEqual(m(x)[0,0,2,-1].item(),1)
        self.assertEqual(F.conv2d(x,m.weight,padding=1)[0,0,2,-1].item(),0)

if __name__=='__main__':unittest.main()
