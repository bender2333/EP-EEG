import json,numpy as np
from pathlib import Path
o={}
for k in [5,2]:
 a=json.load(open(f'out/score-{k}.json'));o[k]={}
 for group,arms in a.items():
  pp=arms['0']['participants'];good=[s for s,x in pp.items() if x['classes']==k]
  rng=np.random.default_rng(611)
  def ci(d):
   d=np.array(d);return [float(d.mean()),np.quantile(d[rng.integers(len(d),size=(100000,len(d)))].mean(1),[.025,.975]).tolist()]
  seed=np.array([arms[str(s)]['balanced'] for s in range(3)])
  d=np.array([np.mean([arms[str(j)]['participants'][s]['balanced'] for j in range(3)]) for s in good])
  cm=np.mean([np.array(arms[str(s)]['cm']) for s in range(3)],axis=0)
  v={'seed_balanced':seed.tolist(),'mean':float(seed.mean()),'sample_sd':float(seed.std(ddof=1)),'complete_subjects':good,'incomplete':{s:x['classes'] for s,x in pp.items() if x['classes']!=k},'mean_accuracy':float(np.mean([arms[str(s)]['accuracy'] for s in range(3)])),'mean_f1':float(np.mean([arms[str(s)]['macro_f1'] for s in range(3)])),'participant_bootstrap':ci(d),'tc_row_normalized_cm':(cm/cm.sum(1,keepdims=True)).tolist(),'controls':{}}
  for c in ['simple','imu']:
   if c not in arms:continue
   a=arms[c];cmm=np.array(a['cm'])
   v['controls'][c]={'balanced':a['balanced'],'accuracy':a['accuracy'],'f1':a['macro_f1'],'row_normalized_cm':(cmm/cmm.sum(1,keepdims=True)).tolist(),'tc_minus_control_paired_ci':ci(d-np.array([a['participants'][s]['balanced'] for s in good]))}
  o[k][group]=v
Path('out/summary.json').write_text(json.dumps(o,indent=2))
