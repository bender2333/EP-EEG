import json,numpy as np
from pathlib import Path
a=json.load(open('out/scores.json'));rng=np.random.default_rng(611);o={}
for k,arms in a.items():
 raw=arms['raw'];o[k]={}
 for arm,ss in arms.items():
  z=np.array([v['balanced'] for v in ss.values()]);cm=np.mean([np.array(v['cm']) for v in ss.values()],axis=0)
  good=[s for s,p in ss['0']['participants'].items() if p['classes']==int(k)]
  d=np.array([np.mean([ss[str(i)]['participants'][s]['balanced']-raw[str(i)]['participants'][s]['balanced'] for i in range(3)]) for s in good])
  ci=np.quantile(d[rng.integers(len(d),size=(100000,len(d)))].mean(1),[.025,.975])
  v={'seed_balanced':z.tolist(),'mean':float(z.mean()),'sd':float(z.std(ddof=1)),'delta_raw':float(d.mean()),'ci95_delta_raw':ci.tolist(),'complete_subjects':good,'recall':(cm.diagonal()/cm.sum(1)).tolist(),'row_normalized_cm':(cm/cm.sum(1,keepdims=True)).tolist(),'accuracy':float(np.mean([v['accuracy'] for v in ss.values()])),'f1':float(np.mean([v['macro_f1'] for v in ss.values()]))}
  o[k][arm]=v
Path('out/summary.json').write_text(json.dumps(o,indent=2))
