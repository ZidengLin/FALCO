"""Train/test a labeled Pins identity head on independent SFace embeddings."""
import argparse,json,hashlib,pickle
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,f1_score
from evaluation_models import ROOT,process
p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);a=p.parse_args()
folder=Path(a.data_dir);classes=sorted(d for d in folder.iterdir() if d.is_dir())
features=[];labels=[];manifest=[];seen=set();failures=[]
for label in classes:
 for image in sorted(label.iterdir()):
  if image.suffix.lower() not in {'.png','.jpg','.jpeg'}:continue
  digest=hashlib.file_digest(open(image,'rb'),'sha256').hexdigest()
  if digest in seen:continue
  seen.add(digest)
  try:
   emb=process(image)['embedding']
   if emb is None:raise ValueError('No detected face')
   features.append(emb);labels.append(label.name);manifest.append({'path':str(image),'label':label.name,'sha256':digest})
  except Exception as e:failures.append({'path':str(image),'error':str(e)})
if len(set(labels))<2:raise ValueError('Need at least two labeled identities; do not invent labels for CelebA-HQ')
x=np.asarray(features);y=np.asarray(labels)
train,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=2026,stratify=y)
model=LinearSVC(C=1,random_state=2026);model.fit(x[train],y[train]);prediction=model.predict(x[test])
out=ROOT/'outputs/identity_classifier';out.mkdir(exist_ok=True,parents=True)
with (out/'classifier.pkl').open('wb') as f:pickle.dump(model,f)
np.savez(out/'features_and_split.npz',features=x,labels=y,train=train,test=test)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
(out/'report.json').write_text(json.dumps({'train_n':len(train),'test_n':len(test),'classes':len(model.classes_),'accuracy':accuracy_score(y[test],prediction),'macro_f1':f1_score(y[test],prediction,average='macro'),'failed':failures},indent=2),encoding='utf-8')
