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
