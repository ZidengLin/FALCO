"""Independent SFace/FER2013 evaluation. No invented identity ground truth."""
import os,json,csv,time,hashlib
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
cv2.setNumThreads(2)
AS=ROOT/'models/pretrained/evaluation';out=ROOT/'outputs/joint_evaluation';out.mkdir(parents=True,exist_ok=True)
det=cv2.FaceDetectorYN.create('models/pretrained/evaluation/yunet.onnx','',(320,320),.7,.3,5000)
rec=cv2.FaceRecognizerSF.create('models/pretrained/evaluation/sface.onnx','')
options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
emotion=ort.InferenceSession(str(AS/'emotion.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
config=json.loads((AS/'emotion_config.json').read_text(encoding='utf-8'));names=[config['id2label'][str(i)] for i in range(7)]
def process(path):
 im=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
 if im is None:raise ValueError('Image unreadable')
 h,w=im.shape[:2];scale=min(1,640/max(h,w));small=cv2.resize(im,(int(w*scale),int(h*scale)))
 det.setInputSize((small.shape[1],small.shape[0]));_,faces=det.detect(small)
 emb=None;crop=im;detected=faces is not None and len(faces)>0
 if detected:
  f=max(faces,key=lambda f:f[2]*f[3]).copy();f[:14]/=scale
  aligned=rec.alignCrop(im,f);emb=rec.feature(aligned).reshape(-1);emb/=np.linalg.norm(emb)
  x,y,bw,bh=f[:4];x0=max(0,int(x));y0=max(0,int(y));x1=min(w,int(x+bw));y1=min(h,int(y+bh));crop=im[y0:y1,x0:x1]
 # Same RGB, resize and [-1,1] preprocessing for all stages. Full-image fallback is recorded.
 pil=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)).resize((224,224),Image.Resampling.BILINEAR)
 x=(np.asarray(pil,dtype=np.float32)/255-.5)/.5;x=x.transpose(2,0,1)[None]
 scores=emotion.run(None,{emotion.get_inputs()[0].name:x})[0].reshape(-1)
 pred=int(scores.argmax());probs=np.exp(scores-scores.max());probs/=probs.sum()
 return {'face_detected':bool(detected),'expression':names[pred],'expression_probabilities':probs.tolist(),'embedding':emb}
rows=[];details=[]
manifest=json.loads((ROOT/'datasets/celeb30/manifest.json').read_text(encoding='utf-8'))
for i,item in enumerate(manifest):
 dest=ROOT/'outputs/batch_m0_pool16_steps50'/f"{i:04d}_{Path(item['path']).stem}"
 row={'sample_id':item['sample_id'],'status':'pending','result_dir':str(dest.relative_to(ROOT))}
 if (dest/'metrics.json').exists():
  try:
   ps={name:process(dest/(name+'.png')) for name in ['original','reconstruction','anonymized']}
   row['status']='ok'
   for name,p in ps.items():row[name+'_face_detected']=p['face_detected'];row[name+'_expression']=p['expression']
   row['expression_consistent']=ps['original']['expression']==ps['anonymized']['expression']
   for name in ['reconstruction','anonymized']:
    e0=ps['original']['embedding'];e1=ps[name]['embedding']
    row[name+'_sface_cosine']=float(e0@e1) if e0 is not None and e1 is not None else None
   row.update({'internal_'+k:v for k,v in json.loads((dest/'metrics.json').read_text(encoding='utf-8')).items()})
   details.append({'sample_id':item['sample_id'],'stages':{n:{k:v for k,v in p.items() if k!='embedding'} for n,p in ps.items()}})
  except Exception as e:row.update(status='evaluation_failed',error=str(e))
 elif (dest/'run.log').exists() and 'Traceback' in (dest/'run.log').read_text(errors='replace'):row['status']='generation_failed'
 rows.append(row);print(row['sample_id'],row['status'],flush=True)
(out/'per_image.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False));(out/'expression_predictions.json').write_text(json.dumps(details,indent=2))
keys=list(dict.fromkeys(k for row in rows for k in row))
with (out/'per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
 wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)
ok=[r for r in rows if r['status']=='ok'];idok=[r for r in ok if r['anonymized_sface_cosine'] is not None]
summary={'planned':len(rows),'evaluated':len(ok),'expression_consistency':sum(r['expression_consistent'] for r in ok)/len(ok) if ok else None,'sface_valid_pairs':len(idok),'mean_independent_sface_cosine':float(np.mean([r['anonymized_sface_cosine'] for r in idok])) if idok else None,'identity_classification_accuracy':None,'identity_reason':'Pins labeled dataset unavailable from public endpoint; CelebA-HQ mirror provides no identity labels. Similarity is not classification accuracy.','scope':'30-image diagnostic sample, no method optimization','expression_labels':names}
# Balanced FER2013 held-out diagnostic sample, not full benchmark.
fer=json.loads((ROOT/'datasets/fer_eval/manifest.json').read_text(encoding='utf-8'));frows=[]
for item in fer:
 try:
  im=Image.open(item['path']).convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
  x=((np.asarray(im,dtype=np.float32)/255-.5)/.5).transpose(2,0,1)[None]
  scores=emotion.run(None,{emotion.get_inputs()[0].name:x})[0].reshape(-1);pred=int(scores.argmax())
  frows.append({**item,'prediction':pred,'correct':pred==item['label']})
 except Exception as e:frows.append({**item,'error':str(e)})
summary['fer_test_sample_n']=len(frows);summary['fer_test_sample_accuracy']=sum(r.get('correct',False) for r in frows)/len(frows) if frows else None
(out/'fer_test_predictions.json').write_text(json.dumps(frows,indent=2))
summary['model_sha256']={p.name:hashlib.file_digest(open(p,'rb'),'sha256').hexdigest() for p in AS.glob('*.onnx')}
(out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));print(json.dumps(summary,indent=2),flush=True)
