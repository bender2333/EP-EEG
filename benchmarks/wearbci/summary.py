#!/usr/bin/env python3
import json,numpy as np,pathlib
MDS=("head","wrist","ankle")
H=(100,250,500)
def summary(p):
 r=[json.loads((p/f"{i:02d}-score.json").read_text()) for i in range(1,9)]
 audit=[json.loads((p/f"{i:02d}-audit.json").read_text()) for i in range(1,9)]
 assert all(a["subject"]==i for i,a in enumerate(r,1))
 lock=json.loads((p/"lock.json").read_text())
 assert all(a["protocol"]==lock["protocol"] for a in r)
 models=r[0]["metrics"].keys()
 fields=("nrmse_by_h","r2_by_h","skill_vs_persist_by_h")
 out={"count_by_subject":[a["n"] for a in audit],"counts_total":np.sum([a["n"] for a in audit],axis=0).tolist(),
      "subject_ids":[a["subject"] for a in r],"metrics":{},"paired":{}}
 rng=np.random.default_rng(611).integers(0,8,(100000,8))
 for m in models:
  out["metrics"][m]={}
  for f in fields:
   v=np.asarray([a["metrics"][m][f] for a in r]);assert v.shape==(8,3) and np.isfinite(v).all()
   out["metrics"][m][f]={"mean":v.mean(0).tolist(),"by_subject":v.tolist(),"ci95":np.quantile(v[rng].mean(1),[.025,.975],axis=0).T.tolist()}
  out["metrics"][m]["physical_rmse"] = np.mean([a["metrics"][m]["rmse_raw"] for a in r],axis=0).tolist()
 for a,b in [("eeg8-100","mean"),("eeg8-100","persistence"),("eeg8-100","imu_history_ridge"),("eeg8-100","eeg8-100-shift5s"),("eeg8-100","eeg8-low"),("eeg8-100","eeg8-band"),("eeg8-100","eeg8-50"),("eeg16-100","eeg16-50"),("eeg16-100","eeg8-100"),("eeg16-50","eeg8-50")]:
  if a not in models or b not in models:continue
  v=np.array([x["metrics"][a]["nrmse_by_h"] for x in r])-np.array([x["metrics"][b]["nrmse_by_h"] for x in r])
  out["paired"][f"{a} minus {b}"]={"mean":v.mean(0).tolist(),"ci95":np.quantile(v[rng].mean(1),[.025,.975],axis=0).T.tolist()}
 records=[f for a in audit for f in a["records"]]
 imu=[next(iter(f["imu_meta"].values())) for f in records]
 out["timestamps"]={"records":len(records),"total_imu_reversal_count":sum(x["reverse"] for x in imu),
                    "max_imu_reversal_ms":max(x["negative_max_ms"] for x in imu),
                    "median_record_imu_p99_dt_ms":float(np.median([x["positive_p99_ms"] for x in imu])),
                    "max_imu_p99_dt_ms":max(x["positive_p99_ms"] for x in imu),
                    "duplicate_imu_timestamp_count":sum(x["duplicate"] for x in imu),
                    "max_eeg_reversal_ms":max(f["eeg_meta"]["negative_max_ms"] for f in records),
                    "invalid_metadata_rows":sum(x["invalid"] for x in imu)+sum(f["eeg_meta"]["invalid"] for f in records)}
 onset=[a["onset_proxy"] for a in r];valid=[x for x in onset if "metrics" in x]
 out["onset_proxy"]={"n_by_subject":[x["n"] for x in onset],"eligible_subject_count":len(valid),
   "mean_nrmse_by_h":{m:np.mean([x["metrics"][m]["nrmse_by_h"] for x in valid],axis=0).tolist() for m in models} if valid else None}
 fit=[json.loads((p/f"{i:02d}-fit.json").read_text()) for i in range(1,9)]
 out["model_parameters"]={m:fit[0]["models"][m]["parameters"] for m in fit[0]["models"]}
 out["model_training_counts"]={m:[x["models"][m]["n_train"] for x in fit] for m in fit[0]["models"]}
 return out
print(json.dumps({m:summary(pathlib.Path("pilot-"+m)) for m in MDS},indent=2))
