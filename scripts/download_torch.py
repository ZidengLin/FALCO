import urllib.request,pathlib,concurrent.futures,time
root=pathlib.Path(__file__).resolve().parents[1]
url='https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-win_amd64.whl'
size=3273066072;step=8*1024*1024;folder=root/'outputs/torch_chunks';folder.mkdir(exist_ok=True)
def get(start):
 end=min(start+step,size)-1;p=folder/str(start)
 if p.exists() and p.stat().st_size==end-start+1:return p
 for attempt in range(6):
  try:
   req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
   with urllib.request.urlopen(req,timeout=120) as r:
    assert r.status==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-')
    b=r.read()
   assert len(b)==end-start+1;p.write_bytes(b);print(start,'ok',flush=True);return p
  except Exception as e:print(start,str(e),flush=True);time.sleep(2)
 raise RuntimeError(str(start))
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:files=list(pool.map(get,range(0,size,step)))
wheel=root/'outputs/torch-2.7.1+cu128-cp311-cp311-win_amd64.whl'
with wheel.open('wb') as out:
 for p in files:
  with p.open('rb') as f:
   while b:=f.read(1024*1024):out.write(b)
print('ASSEMBLED',wheel,flush=True)
