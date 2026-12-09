import json,random,urllib.request,urllib.parse,time,concurrent.futures,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
meta=json.loads((ROOT/'outputs/pins_mirror_metadata.json').read_text(encoding='utf-8'));revision=meta['sha']
rows=json.loads((ROOT/'outputs/pins_mirror_tree.json').read_text());groups={};seen=set()
for r in rows:
 if r['type']!='file' or not r['path'].lower().endswith(('.jpg','.jpeg','.png')):continue
 if r['oid'] in seen:continue
 seen.add(r['oid']);groups.setdefault(r['path'].split('/')[-2],[]).append(r)
rng=random.Random(2026);manifest=[]
for label,files in sorted(groups.items()):
 files=sorted(files,key=lambda r:r['path']);rng.shuffle(files)
 for i,r in enumerate(files[:20]):
  manifest.append({'label':label,'split':'train' if i<15 else 'test','source_path':r['path'],'source_blob_oid':r['oid'],'path':f'datasets/pins_subset/{label}/{i:02d}_'+r['path'].split('/')[-1]})
def get(item):
 path=ROOT/item['path'];path.parent.mkdir(parents=True,exist_ok=True)
 url='https://huggingface.co/datasets/AI-Solutions-KK/face_recognition_dataset/resolve/'+revision+'/'+urllib.parse.quote(item['source_path'],safe='/')
 for attempt in range(6):
  try:
   if not path.exists() or path.stat().st_size<1000:
    with urllib.request.urlopen(url,timeout=50) as r:content=r.read()
    if not content.startswith((b'\xff\xd8',b'\x89PNG')):raise ValueError('Not an image')
    path.write_bytes(content)
   item['sha256']=hashlib.file_digest(open(path,'rb'),'sha256').hexdigest();item['status']='ok';return item
  except Exception as e:err=str(e);time.sleep(1)
 item.update(status='failed',error=err);return item
out=ROOT/'datasets/pins_subset';out.mkdir(parents=True,exist_ok=True);results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
 for i,r in enumerate(pool.map(get,manifest)):
  results.append(r)
  if i%100==0:print('Downloaded',i+1,'/',len(manifest),flush=True)
(out/'manifest.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'provenance.json').write_text(json.dumps({'url':'https://huggingface.co/datasets/AI-Solutions-KK/face_recognition_dataset','revision':revision,'mirror_images':17534,'mirror_classes':105,'sampling':'20 per identity, seed2026, 15 train +5 test; exact git-blob duplicates removed before split','scope':'subset diagnostic, not complete Pins benchmark','original_kaggle_files_byte_identity':'not independently verified'},indent=2))
print('DONE',len(results),'failed',sum(r['status']!='ok' for r in results),flush=True)
