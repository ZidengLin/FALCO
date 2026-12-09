import urllib.request,json
u='https://huggingface.co/api/datasets/AI-Solutions-KK/face_recognition_dataset/tree/main/face_recognition_dataset?recursive=true&limit=1000'
allrows=[]
while u:
 with urllib.request.urlopen(u,timeout=40) as r:
  rows=json.load(r);allrows.extend(rows);link=r.headers.get('Link','');u=link.split('<')[1].split('>')[0] if 'rel="next"' in link else None
 print('Listed',len(allrows),flush=True)
open('outputs/pins_mirror_tree.json','w').write(json.dumps(allrows))
from collections import Counter
files=[r for r in allrows if r['type']=='file' and r['path'].lower().endswith(('.jpg','.png','.jpeg'))]
counts=Counter(r['path'].split('/')[-2] for r in files)
print('Images',len(files),'classes',len(counts),'min',min(counts.values()),'max',max(counts.values()))
