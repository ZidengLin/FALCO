import json,pickle,csv
import numpy as np
from pathlib import Path
from run_pins_identity import ROOT,embedding
out=ROOT/'outputs/pins_identity';paired=json.loads((ROOT/'datasets/pins_paired30/manifest.json').read_text(encoding='utf-8'))
with (out/'classifier.pkl').open('rb') as f:model=pickle.load(f)
rows=[]
for i,r in enumerate(paired):
 d=ROOT/'outputs/pins_falco30'/f"{i:04d}_{r['sample_id']}";row={'sample_id':r['sample_id'],'true_identity':r['label'],'status':'ok'};feats={}
 for name,path in [('original',ROOT/r['paired_path']),('reconstruction',d/'reconstruction.png'),('anonymous',d/'anonymized.png')]:
  try:
   e=embedding(path);feats[name]=e;pred=str(model.predict(e[None])[0]);row[name+'_prediction']=pred;row[name+'_correct']=pred==r['label']
  except Exception as e:row[name+'_error']=str(e);row[name+'_correct']=None;row['status']='incomplete'
 if 'original' in feats and 'anonymous' in feats:row['independent_sface_cosine']=float(feats['original']@feats['anonymous'])
 rows.append(row)
valid=[r for r in rows if r['original_correct'] is not None and r['anonymous_correct'] is not None]
n=len(valid);anon_correct=sum(r['anonymous_correct'] for r in valid);unknown=len(rows)-n
report={'planned_pairs':len(rows),'valid_pairs':n,'unknown_or_failed':unknown,'original_correct_on_paired_subset':sum(r['original_correct'] for r in valid),'original_accuracy_on_paired_subset':sum(r['original_correct'] for r in valid)/n if n else None,'anonymous_original_identity_correct':anon_correct,'anonymous_original_identity_accuracy':anon_correct/n if n else None,'leakage_lower_bound_all_planned':anon_correct/len(rows),'leakage_upper_bound_all_planned':(anon_correct+unknown)/len(rows),'classifier_classes':len(model.classes_),'mean_independent_sface_cosine':float(np.mean([r['independent_sface_cosine'] for r in valid])) if n else None,'scope':'30 held-out Pins-mirror test images, 30 identities; training head never uses these images; no method tuning'}
(out/'anonymous_report.json').write_text(json.dumps(report,indent=2))
(out/'anonymous_predictions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
keys=list(dict.fromkeys(k for r in rows for k in r))
with (out/'anonymous_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
print(json.dumps(report,indent=2))
