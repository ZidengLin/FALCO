import urllib.request,urllib.parse,json,base64,concurrent.futures,pathlib
root=pathlib.Path('datasets/fer_eval');records=[]
def get(offset):
 q=urllib.parse.urlencode({'dataset':'Jeneral/fer-2013','config':'default','split':'test','offset':offset,'length':100})
 try:
  d=json.load(urllib.request.urlopen('https://datasets-server.huggingface.co/rows?'+q,timeout=40))
  result=[]
  for r in d['rows']:
   row=r['row'];label=row['labels']
   f=root/f"test_{r['row_idx']:05d}.jpg";f.write_bytes(base64.b64decode(row['img_bytes']));result.append({'path':str(f),'label':label,'row_index':r['row_idx']})
  print(offset,len(result),flush=True);return result
 except Exception as e:print(offset,e,flush=True);return []
with concurrent.futures.ThreadPoolExecutor(max_workers=7) as p:
 for rs in p.map(get,[0,1000,1200,2400,4300,5600,6800]):records.extend(rs)
from collections import Counter
counts=Counter();selected=[]
for r in records:
 if counts[r['label']]<30:selected.append(r);counts[r['label']]+=1
records=selected
print('Counts',dict(counts))
(root/'manifest.json').write_text(json.dumps(records,indent=2))
