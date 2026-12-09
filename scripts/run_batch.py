"""Run identical settings on explicit input folder; preserve failures and per-image metrics."""
import argparse,subprocess,sys,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True);p.add_argument('--output-root',default=None);p.add_argument('--margin',type=float,default=0);p.add_argument('--pool',type=int,default=16);p.add_argument('--steps',type=int,default=50)
a=p.parse_args();folder=Path(a.input_dir).resolve();images=sorted(x for x in folder.iterdir() if x.suffix.lower() in {'.png','.jpg','.jpeg'})
if not images:p.error('No input images')
out=Path(a.output_root) if a.output_root else ROOT/'outputs'/f'batch_m{a.margin}_pool{a.pool}_steps{a.steps}';out.mkdir(parents=True,exist_ok=True)
rows=[]
for i,image in enumerate(images):
    dest=out/f'{i:04d}_{image.stem}';dest.mkdir(exist_ok=True)
    with (dest/'run.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,str(ROOT/'scripts/run_smoke.py'),'--input',str(image),'--output-dir',str(dest),'--margin',str(a.margin),'--pool',str(a.pool),'--steps',str(a.steps)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    row={'input':str(image),'status':'ok' if result.returncode==0 else 'failed','result_dir':str(dest)}
    if result.returncode==0:row.update(json.loads((dest/'metrics.json').read_text()))
    rows.append(row);(out/'summary.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
keys=list(dict.fromkeys(k for row in rows for k in row))
with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
print('Completed',len(rows),'inputs; failed',sum(r['status']=='failed' for r in rows),'; results:',out)
