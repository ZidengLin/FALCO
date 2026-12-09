"""Train a fixed 105-class linear head on SFace; evaluate disjoint Pins images."""
import os,json,hashlib,pickle,random,csv,time
from pathlib import Path
import numpy as np,cv2
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);cv2.setNumThreads(2)
out=ROOT/'outputs/pins_identity';out.mkdir(parents=True,exist_ok=True)
det=cv2.FaceDetectorYN.create('models/pretrained/evaluation/yunet.onnx','',(320,320),.7,.3,5000)
rec=cv2.FaceRecognizerSF.create('models/pretrained/evaluation/sface.onnx','')
def embedding(path):
 im=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
 if im is None:raise ValueError('Unreadable image')
 h,w=im.shape[:2];scale=min(1,640/max(h,w));small=cv2.resize(im,(max(1,int(w*scale)),max(1,int(h*scale))))
 det.setInputSize((small.shape[1],small.shape[0]));_,faces=det.detect(small)
 if faces is None:raise ValueError('No detected face')
 face=max(faces,key=lambda f:f[2]*f[3]).copy();face[:14]/=scale
 aligned=rec.alignCrop(im,face);feat=rec.feature(aligned).reshape(-1);return feat/np.linalg.norm(feat)
def main():
 records=json.loads((ROOT/'datasets/pins_subset/manifest.json').read_text(encoding='utf-8'))
 assert len({r['label'] for r in records})==105
 trainsha={r['sha256'] for r in records if r['split']=='train' and r['status']=='ok'}
 testsha={r['sha256'] for r in records if r['split']=='test' and r['status']=='ok'}
 assert not trainsha&testsha,'Exact duplicate leakage'
 cache=out/'embedding_cache.npz';features={}
 if cache.exists():
  c=np.load(cache);features=dict(zip(c['keys'].tolist(),c['features']))
 rows=[];start=time.time()
 for i,r in enumerate(records):
  row=dict(r)
  try:
   if r['status']!='ok':raise ValueError('Download failed')
   if r['sha256'] not in features:features[r['sha256']]=embedding(ROOT/r['path'])
   row['embedding_ok']=True
  except Exception as e:row.update(embedding_ok=False,error=str(e))
  rows.append(row)
  if i%100==0:
   print('Embedded',i+1,'/',len(records),flush=True)
   np.savez(cache,keys=np.array(list(features)),features=np.array(list(features.values())))
 np.savez(cache,keys=np.array(list(features)),features=np.array(list(features.values())))
 train=[r for r in rows if r['split']=='train' and r['embedding_ok']]
 test=[r for r in rows if r['split']=='test'];valid=[r for r in test if r['embedding_ok']]
 model=LinearSVC(C=1,random_state=2026);model.fit(np.array([features[r['sha256']] for r in train]),[r['label'] for r in train])
 assert len(model.classes_)==105
 with (out/'classifier.pkl').open('wb') as f:pickle.dump(model,f)
 pred=model.predict(np.array([features[r['sha256']] for r in valid]))
 for r,y in zip(valid,pred):r.update(prediction=str(y),correct=y==r['label'])
 for r in test:
  if not r['embedding_ok']:r.update(prediction=None,correct=False)
 report={'dataset':'Pins-compatible public mirror subset','classes':105,'planned_train':1575,'planned_test':525,'valid_train':len(train),'valid_test':len(valid),'test_correct':sum(r['correct'] for r in test),'accuracy_all_planned_test':sum(r['correct'] for r in test)/len(test),'accuracy_detected_test':accuracy_score([r['label'] for r in valid],pred),'macro_f1_detected_test':f1_score([r['label'] for r in valid],pred,average='macro'),'exact_train_test_overlap':0,'seconds':time.time()-start,'pretrained_backbone':'OpenCV SFace','head':'LinearSVC C=1, random_state=2026','scope':'stratified 20 images per identity; not full-data benchmark; near-duplicate leakage not audited'}
 (out/'baseline_report.json').write_text(json.dumps(report,indent=2))
 (out/'test_predictions.json').write_text(json.dumps(test,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'extraction_records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
 # Pick 30 held-out images from 30 identities before looking at correctness.
 labels=sorted(model.classes_.tolist());random.Random(2027).shuffle(labels)
 paired=[];inputs=ROOT/'datasets/pins_paired30/images';inputs.mkdir(parents=True,exist_ok=True)
 import shutil
 for i,label in enumerate(labels[:30]):
  r=sorted([r for r in test if r['label']==label],key=lambda r:r['path'])[0]
  path=inputs/f'pins_{i:03d}.jpg';shutil.copy2(ROOT/r['path'],path)
  paired.append({**r,'sample_id':path.stem,'paired_path':str(path.relative_to(ROOT)).replace(chr(92),'/')})
 (ROOT/'datasets/pins_paired30/manifest.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
