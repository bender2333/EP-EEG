from pathlib import Path
import json,numpy as np
p=Path('out');fs=[json.loads(f.read_text()) for f in sorted(p.glob('*/fit.json'))];ss=[json.loads(f.read_text()) for f in sorted(p.glob('*/score.json'))]
assert len(fs)==len(ss)==40
rng=np.random.default_rng(611)
result={}
for pl in ['head','left_wrist','right_wrist','left_ankle','right_ankle']:
 a=[r for r in ss if r['placement']==pl and 'excluded' not in r];b=[r for r in fs if r['placement']==pl and 'excluded' not in r]
 o={'subjects':[r['subject'] for r in a],'train':sum(x['n_train'] for x in b),'val':sum(x['n_val'] for x in b),'test':sum(x['n_test'] for x in a),'metrics':{},'paired':{},'individual':[{k:r[k] for k in ('subject','n_test','metrics')} for r in a]}
 for arm in a[0]['metrics']:
  o['metrics'][arm]={k:float(np.mean([r['metrics'][arm][k] for r in a if r['metrics'][arm][k] is not None])) if any(r['metrics'][arm][k] is not None for r in a) else None for k in ['r2','nrmse','corr']}
 for control in ['mean','context','ridge','tc_shuffle','tc_low','tc_band','tc_first','tc_last']:
  d=np.array([r['metrics']['tc_raw']['r2']-r['metrics'][control]['r2'] for r in a])
  draws=d[rng.integers(0,len(d),(100000,len(d)))].mean(1)
  o['paired']['raw_minus_'+control]={'mean':float(d.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist()}
 h=[r['head_intersection'] for r in a if 'head_intersection' in r]
 if h:o['head_intersection']={'n_subjects':len(h),'n':sum(r['head']['n'] for r in h),'head_r2':float(np.mean([r['head']['r2'] for r in h])),'eeg_r2':float(np.mean([r['eeg']['r2'] for r in h]))}
 result[pl]=o
records=[r for s in ss for r in s['audit']['records']]
result['timestamp_audit']={k:{'max_reversal_ms':max(r[k]['max_reversal_ms'] for r in records),'max_p99_interval_ms':max(r[k]['p99_positive_interval_ms'] for r in records),'median_p99_interval_ms':float(np.median([r[k]['p99_positive_interval_ms'] for r in records]))} for k in ['EEG','IMU']}
Path('results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
for pl,o in result.items():
 if 'paired' in o:print(pl,{k:(round(v['mean'],3),[round(a,3) for a in v['ci95']]) for k,v in o['paired'].items() if k in ['raw_minus_context','raw_minus_tc_shuffle','raw_minus_mean']})
print(result['timestamp_audit'])
