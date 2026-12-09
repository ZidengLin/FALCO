import urllib.request,json,concurrent.futures,pathlib,time,base64
root=pathlib.Path.cwd()
def dl(url,path):
 p=root/path;p.parent.mkdir(parents=True,exist_ok=True)
 for i in range(4):
  try:
   with urllib.request.urlopen(url,timeout=60) as r,p.open('wb') as out:
    while b:=r.read(65536):out.write(b)
   print('OK',path,p.stat().st_size,flush=True);return
  except Exception as e:print('retry',path,str(e),flush=True)
 raise RuntimeError(path)
def celeb():
 d=json.load(urllib.request.urlopen('https://datasets-server.huggingface.co/rows?dataset=mattymchen/celeba-hq&config=default&split=validation&offset=0&length=30',timeout=60));manifest=[]
 def one(row):
  i=row['row_idx'];path=f'datasets/celeb30/images/val_{i:05d}.jpg';dl(row['row']['image']['src'],path);return {'sample_id':f'val_{i:05d}','path':path,'row_index':i,'dataset':'mattymchen/celeba-hq','split':'validation','identity_label':None}
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as p:manifest=list(p.map(one,d['rows']))
 (root/'datasets/celeb30/manifest.json').write_text(json.dumps(manifest,indent=2))
modelbase='https://huggingface.co/onnx-community/vit-face-expression-ONNX/resolve/main/'
jobs=[(modelbase+'onnx/model_quantized.onnx','models/pretrained/evaluation/emotion.onnx'),(modelbase+'config.json','models/pretrained/evaluation/emotion_config.json'),(modelbase+'preprocessor_config.json','models/pretrained/evaluation/emotion_preprocessor.json'),('https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx','models/pretrained/evaluation/sface.onnx'),('https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx','models/pretrained/evaluation/yunet.onnx')]
with concurrent.futures.ThreadPoolExecutor(max_workers=7) as p:
 futures=[p.submit(dl,*j) for j in jobs]+[p.submit(celeb)]
 for f in futures:
  try:f.result()
  except Exception as e:print('FAILED',e,flush=True)
