import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from models.stylegan2.op.fused_act import fused_leaky_relu
from models.stylegan2.op.upfirdn2d import upfirdn2d
x=torch.randn(1,2,4,4,dtype=torch.double,requires_grad=True)
b=torch.randn(2,dtype=torch.double,requires_grad=True)
assert torch.autograd.gradcheck(lambda a,c:fused_leaky_relu(a,c),(x,b))
k=torch.tensor([[1.,2.,1.],[2.,4.,2.],[1.,2.,1.]],dtype=torch.double)/16
assert torch.autograd.gradcheck(lambda a:upfirdn2d(a,k,up=2,down=1,pad=(1,1)),(x,))
print('Portable bias activation / resampling gradient checks passed')
