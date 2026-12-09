"""Small, reproducible FALCO validation. Not a full-paper benchmark."""
import os,sys,json,time,argparse,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
# Run only after official archive SHA checks have succeeded. Legacy checkpoints require pickle loading.
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
import torch
from torchvision import transforms
from PIL import Image,ImageDraw
from models.load_generator import load_generator
from models.psp import pSp
from lib import AttrLoss,IDLoss,LatentCode

def image(x):
    x=x.detach().float().cpu().squeeze(0)
    x=(x-x.min())/(x.max()-x.min()).clamp_min(1e-8)
    return transforms.ToPILImage()(x)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',default='datasets/smoke/images/00080.png')
    ap.add_argument('--pool',type=int,default=16);ap.add_argument('--steps',type=int,default=50)
    ap.add_argument('--output-dir',default=None)
    ap.add_argument('--margin',type=float,default=0.0);ap.add_argument('--seed',type=int,default=2026)
    a=ap.parse_args()
    if a.pool<1 or a.steps<1:ap.error('pool and steps must be positive')
    torch.manual_seed(a.seed);torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=Path(a.output_dir) if a.output_dir else ROOT/'outputs'/f'smoke_m{a.margin}_steps{a.steps}_pool{a.pool}';out.mkdir(parents=True,exist_ok=True)
    start=time.time();print('device',device,flush=True)
    pil=Image.open(a.input).convert('RGB');pil.save(out/'original.png')
    x=transforms.ToTensor()(pil.resize((1024,1024))).unsqueeze(0).to(device)
    # Input from CelebA-HQ is already aligned; no additional landmark-based realignment.
    ckpt_path='models/pretrained/e4e/e4e_ffhq_encode.pt'
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    opts=ckpt['opts'];opts.update(checkpoint_path=ckpt_path,device=device)
    net=pSp(argparse.Namespace(**opts)).eval().to(device).requires_grad_(False)
    xx=transforms.Normalize([.5]*3,[.5]*3)(torch.nn.functional.interpolate(x,size=(256,256),mode='bilinear',align_corners=False))
    with torch.no_grad():
        w=net.encoder(xx)
        if opts.get('start_from_latent_avg'):w=w+net.latent_avg.repeat(w.shape[0],1,1)
    w=w.detach();torch.save(w.cpu(),out/'inverted.pt');del net,ckpt,xx;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    print('Inversion complete',flush=True)
    G=load_generator('stylegan2_ffhq1024',latent_is_w=True).eval().to(device).requires_grad_(False)
    with torch.no_grad():recon=G(w);image(recon).save(out/'reconstruction.png')
    attr=AttrLoss('farl',use_cuda=device=='cuda').eval().requires_grad_(False)
    # FaRL feature matching, used for small-pool nearest-neighbor selection.
    def features(img):
        prepared=transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))(attr.feat_ext_transform(img))
        return torch.nn.functional.normalize(attr.feat_ext_model(prepared),dim=-1)
    best=float('inf');candidate=None
    with torch.no_grad():
        target=features(x)
        for i in range(a.pool):
            code=G.get_w(torch.randn(1,512,device=device),truncation=.7)
            fake=G(code);distance=(1-(features(fake)*target).sum()).item()
            if distance<best:best=distance;candidate=code.detach();image(fake).save(out/'candidate.png')
            print('candidate',i+1,a.pool,distance,flush=True)
    ids=IDLoss(a.margin).eval().to(device).requires_grad_(False)
    latent=LatentCode(w,candidate,0,str(out)).to(device)
    optimizer=torch.optim.Adam([p for p in latent.parameters() if p.requires_grad],lr=.01)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,[int(.75*a.steps),int(.9*a.steps)],gamma=.8)
    history=[]
    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,enabled=device=='cuda'):
            generated=G(latent());identity=ids(generated,x);attribute=attr(x,generated)
            loss=10*identity+.1*attribute
        loss.backward();optimizer.step();scheduler.step()
        history.append({'step':step+1,'loss':loss.item(),'identity_loss':identity.item(),'attribute_loss':attribute.item()})
        if step%10==0:print(history[-1],flush=True)
    with torch.no_grad():
        anon=G(latent());image(anon).save(out/'anonymized.png');torch.save(latent().cpu(),out/'anonymized_latent.pt')
        f0=ids.extract_feats(ids.id_transform(x));fr=ids.extract_feats(ids.id_transform(recon));fa=ids.extract_feats(ids.id_transform(anon))
        metrics={'reconstruction_id_cosine':(f0*fr).sum().item(),'anonymous_id_cosine':(f0*fa).sum().item(),
                 'attribute_loss':attr(x,anon).item()}
    metrics.update(seconds=time.time()-start,peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9 if device=='cuda' else 0)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'history.json').write_text(json.dumps(history,indent=2))
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    grid=Image.new('RGB',(256*4,288),'white');draw=ImageDraw.Draw(grid)
    for i,(name,label) in enumerate([('original','Original'),('reconstruction','Reconstruction'),('candidate','Candidate'),('anonymized','Anonymized')]):
        grid.paste(Image.open(out/(name+'.png')).resize((256,256)),(i*256,32));draw.text((i*256+8,8),label,fill='black')
    grid.save(out/'comparison.png');print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
