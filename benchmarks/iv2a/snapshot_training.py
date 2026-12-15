import torch,tarfile,io,hashlib,json,pathlib,re,sys,numpy as np
root=pathlib.Path('full-receipts')
def read(p):
 with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType,np.dtypes.Int32DType]):
  return torch.load(io.BytesIO(p),map_location='cpu',weights_only=True)
def audit(a):
 if torch.is_tensor(a): assert a.numel()<=120000
 elif isinstance(a,dict):
  for k,v in a.items():
   assert not any(x in str(k).lower() for x in ('secret','password','credential','api_key','dataset','raw_data'))
   audit(v)
 elif isinstance(a,(list,tuple)):
  for v in a: audit(v)
 elif isinstance(a,str):
  assert not re.search(r'(gh[pousr]_|github_pat_|Bearer |://[^ /]+:[^ /]+@|BEGIN PRIVATE KEY)',a)
 else: assert a is None or isinstance(a,(int,float,bool,np.generic)),type(a)
def sha(b):return hashlib.sha256(b).hexdigest()
if __name__ == '__main__':
    final=pathlib.Path('EP-EEG-IV2a-recovery.tar.gz')
    files=[]
    for p in sorted(root.glob('*.recovery/last.ckpt')):
     n=p.parent.name
     if (root/(n.removesuffix('.recovery')+'.json')).exists():continue
     _,model,subject,seed=re.fullmatch(r'(archived|matched)-(TCFormer|ATCNet)-(A[0-9]{2})-s([0-4]).recovery',n).groups()
     content=p.read_bytes(); d=read(content)
     assert set(d)<={'epoch','global_step','pytorch-lightning_version','state_dict','loops','callbacks','optimizer_states','lr_schedulers','hparams_name','hyper_parameters'}
     audit(d)
     config=next(pathlib.Path('TCFormer/results',model,'2a','aug-False').glob(f'{model}_bcic2a_seed-{seed}_*/config.yaml'))
     files.append((n,content,{'sha256':sha(content),'epoch':d['epoch'],'step':d['global_step'],'subject':subject,'seed':int(seed),'model':model,'config_sha256':sha(config.read_bytes())}))
    assert files
    with tarfile.open(final.with_suffix('.tmp'),'w:gz') as t:
     for job,b,m in files:
      i=tarfile.TarInfo(job+'/last.ckpt');i.size=len(b);t.addfile(i,io.BytesIO(b))
     b=json.dumps({'branch':'ep-eeg/tcformer-atcnet-repro','study_commit':sys.argv[1],'official_commit':'701a361640708ef1cc07cf22660d47edc6d9bf3c','jobs':{job:m for job,b,m in files}},indent=2).encode()
     i=tarfile.TarInfo('manifest.json');i.size=len(b);t.addfile(i,io.BytesIO(b))
    final.with_suffix('.tmp').replace(final)
    print(json.dumps({'path':str(final.resolve()),'size':final.stat().st_size,'sha256':sha(final.read_bytes()),'jobs':[(j,m['epoch']) for j,b,m in files]}))
