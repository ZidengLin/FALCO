"""Resumable range download; verifies author-published SHA256 before extraction."""
import ast,pathlib,urllib.request,hashlib,tarfile,json,concurrent.futures,time,os
ROOT=pathlib.Path(__file__).resolve().parents[1]
def request(url,headers=None):
    return urllib.request.urlopen(urllib.request.Request(url,headers=headers or {}),timeout=90)
def one(item):
    name,url,sha=item;target=ROOT/'models/pretrained';target.mkdir(parents=True,exist_ok=True)
    dest=target/(name+'.tar');partial=target/(name+'.tar.part')
    if dest.exists() and hashlib.file_digest(open(dest,'rb'),'sha256').hexdigest()==sha:
        with tarfile.open(dest) as t:t.extractall(target,filter='data')
        return {'name':name,'status':'ok','sha256':sha}
    try:
        with request(url,{'Range':'bytes=0-0'}) as r:
            cr=r.headers.get('Content-Range','')
            if r.status!=206 or '/' not in cr:raise ValueError('not a range-capable archive')
            total=int(cr.split('/')[-1])
        if dest.exists() and not partial.exists():dest.replace(partial)
        prefix=partial.stat().st_size if partial.exists() else 0
        if prefix>total:raise ValueError('partial exceeds total')
        chunks=target/(name+'_chunks');chunks.mkdir(exist_ok=True)
        ranges=[(s,min(s+8*1024*1024,total)-1) for s in range(prefix,total,8*1024*1024)]
        def get(pair):
            start,end=pair;f=chunks/str(start)
            if f.exists() and f.stat().st_size==end-start+1:return f
            last=None
            for attempt in range(20):
                try:
                    tmp=f.with_suffix('.partial')
                    offset=tmp.stat().st_size if tmp.exists() else 0
                    pos=start+offset
                    with request(url,{'Range':f'bytes={pos}-{end}'}) as r:
                        if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {pos}-'):raise ValueError('wrong range')
                        with tmp.open('ab') as sink:
                            while block:=r.read(65536):sink.write(block)
                    if tmp.stat().st_size!=end-start+1:raise ValueError('truncated chunk')
                    data=tmp.read_bytes()
                    f.write_bytes(data);print(name,start,end,'ok',flush=True);return f
                except Exception as e:last=e;time.sleep(2)
            raise RuntimeError(str(last))
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:files=list(pool.map(get,ranges))
        with partial.open('ab') as out:
            for f in files:
                with f.open('rb') as src:
                    while b:=src.read(1024*1024):out.write(b)
        actual=hashlib.file_digest(open(partial,'rb'),'sha256').hexdigest()
        if actual!=sha:raise ValueError('SHA mismatch; original partial may be truncated or wrong')
        partial.replace(dest)
        with tarfile.open(dest) as t:t.extractall(target,filter='data')
        print('VERIFIED',name,flush=True);return {'name':name,'status':'ok','sha256':sha}
    except Exception as e:print('FAILED',name,e,flush=True);return {'name':name,'status':'failed','error':str(e)}
if __name__=='__main__':
    items=[]
    for n in ast.parse((ROOT/'lib/config.py').read_text()).body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['GENFORCE','E4E','SFD','FARL','ARCFACE']:
            items.append((n.targets[0].id.lower(),*ast.literal_eval(n.value)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:result=list(pool.map(one,items))
    # The author e4e archive includes the same IR-SE50 used for identity loss.
    e4e_ok=any(r['name']=='e4e' and r['status']=='ok' for r in result)
    source=ROOT/'models/pretrained/e4e/model_ir_se50.pth'
    if e4e_ok and source.exists() and any(r['name']=='arcface' and r['status']!='ok' for r in result):
        import shutil
        dest=ROOT/'models/pretrained/arcface/model_ir_se50.pth';dest.parent.mkdir(exist_ok=True)
        shutil.copy2(source,dest)
        result.append({'name':'arcface_fallback','status':'ok','source':'SHA-verified official e4e archive','sha256':hashlib.file_digest(open(dest,'rb'),'sha256').hexdigest()})
    (ROOT/'outputs/download_status.json').write_text(json.dumps(result,indent=2))
