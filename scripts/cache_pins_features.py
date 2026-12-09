import os,sys,time,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'scripts')
from run_pins_identity import ROOT,embedding
out=ROOT/'outputs/pins_identity';out.mkdir(parents=True,exist_ok=True);cache=out/'embedding_cache.npz';features={}
if cache.exists():
 c=np.load(cache);features=dict(zip(c['keys'].tolist(),c['features']))
files=list((ROOT/'datasets/pins_subset').rglob('*.jpg'));ok=0;fail=0
for p in files:
 try:
  if time.time()-p.stat().st_mtime<3:continue
  key=hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
  if key not in features:features[key]=embedding(p)
  ok+=1
 except Exception:fail+=1
np.savez(cache,keys=np.array(list(features)),features=np.array(list(features.values())))
print('Cached embeddings',len(features),'images',len(files),'failed detection/unreadable',fail,flush=True)
