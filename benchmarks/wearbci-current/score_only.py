"""Post-lock reporting-only fix: robust undefined constant correlations. No fitting."""
import current as c
import numpy as np
import json
def metrics(y,p,mu,sd,valid):
 y,p,mu,sd=map(lambda a:np.asarray(a,dtype=np.float64),(y,p,mu,sd))
 yy=(y-mu)/sd;pp=(p-mu)/sd
 err=((yy-pp)**2)[:,valid].mean();ref=(yy**2)[:,valid].mean()
 cor=[]
 for j in range(6):
  if np.ptp(y[:,j])>1e-8 and np.ptp(p[:,j])>1e-8:
   r=np.corrcoef(y[:,j],p[:,j])[0,1]
   if np.isfinite(r):cor.append(float(r))
 return {'n':len(y),'r2':float(1-err/ref) if ref>0 else None,'nrmse':float(np.sqrt(err)),'corr':float(np.mean(cor)) if cor else None,'corr_axes':len(cor),'axis_rmse':np.sqrt(((y-p)**2).mean(0)).tolist()}
c.metrics=metrics
lock=json.loads((c.OUT/'LOCK.json').read_text())
assert lock['source_sha']==c.sha(c.__file__)
assert all(c.sha(k)==v for k,v in lock['fits'].items())
for s in c.SUBS:
 for pl in c.PL:
  d=c.OUT/f'{s}-{pl}';r=c.score(s,pl);c.dump(d/'score.json',r);print(s,pl,r.get('n_test'),flush=True)
