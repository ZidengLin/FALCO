"""Read-only environment/assets check; exits nonzero until ready."""
import json,sys,subprocess,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
report={'python':sys.version,'executable':sys.executable,'modules':{},'weights':{},'ready':False}
for name in ['torch','torchvision','clip','numpy','scipy','sklearn','skimage','cv2','PIL']:
    report['modules'][name]=importlib.util.find_spec(name) is not None
if report['modules']['torch']:
    try:
        import torch
        report['torch']=torch.__version__;report['cuda_runtime']=torch.version.cuda
        report['cuda_available']=torch.cuda.is_available()
        if torch.cuda.is_available():
            report['gpu']=torch.cuda.get_device_name(0)
            report['cuda_smoke']=(torch.ones(8,device='cuda')*2).sum().item()==16
    except Exception as e: report['torch_error']=str(e)
for name in ['genforce/stylegan2_ffhq1024.pth','e4e/e4e_ffhq_encode.pt','arcface/model_ir_se50.pth','farl/FaRL-Base-Patch16-LAIONFace20M-ep64.pth']:
    path=ROOT/'models/pretrained'/name;report['weights'][name]=path.exists() and path.stat().st_size>1000000
report['sample']=(ROOT/'datasets/smoke/images/00080.png').exists()
report['ready']=all(report['modules'].values()) and all(report['weights'].values()) and report.get('cuda_smoke',False) and report['sample']
(ROOT/'outputs').mkdir(exist_ok=True)
(ROOT/'outputs/preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2));sys.exit(0 if report['ready'] else 1)
