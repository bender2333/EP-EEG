#!/usr/bin/env python3
import json,pathlib,numpy as np
p=pathlib.Path("pilot");subs=(1,3,4,5,6,7)
lock=json.loads((p/"lock.json").read_text())
rs=[json.loads((p/f"{s:02d}-score.json").read_text()) for s in subs]
assert all(x["subject"]==s and x["protocol"]==lock["protocol"] for s,x in zip(subs,rs))
f=[json.loads((p/f"{s:02d}-fit.json").read_text()) for s in subs]
models=list(rs[0]["metrics"])
R=np.random.default_rng(611).integers(0,6,(100000,6))
out={"subjects":subs,"horizons_s":[.25,.5,1.],"models":{},"paired":{}}
for m in models:
 z=out["models"].setdefault(m,{})
 for k in ("ap","prevalence","sensitivity","false_alarms_per_min"):
  a=np.asarray([[v[k] for v in r["metrics"][m]] for r in rs],dtype=float)
  assert a.shape==(6,3) and np.isfinite(a).all()
  z[k]={"mean":a.mean(0).tolist(),"by_subject":a.tolist(),"ci95":np.quantile(a[R].mean(1),[.025,.975],axis=0).T.tolist()}
 z["median_lead_by_subject"]=[[v["median_lead"] for v in r["metrics"][m]] for r in rs]
 z["hits_total"]=np.sum([[v["hits"] for v in r["metrics"][m]] for r in rs],axis=0).tolist()
 z["false_total"]=np.sum([[v["false_alarms"] for v in r["metrics"][m]] for r in rs],axis=0).tolist()
 for r in rs:
  for v in r["metrics"][m]:
   assert v["hits"]<=v["all_detected"] and v["ap"]>=0 and v["false_alarms"]>=0
for a,b in [("motor04","cue"),("motor01","cue"),("motorERD","cue"),("motor04","peripheral04"),("motor04","eog04"),("motor04","older_motor04"),("motor04","acc"),("motor04","cue_acc"),("motor04_cue_acc","cue_acc"),("tc_motor04","cue"),("tc_motor04","tc_peripheral04"),("tc_motor04","motor04")]:
 d=np.array(out["models"][a]["ap"]["by_subject"])-np.array(out["models"][b]["ap"]["by_subject"])
 out["paired"][a+" minus "+b]={"mean_ap_delta":d.mean(0).tolist(),"ci95":np.quantile(d[R].mean(1),[.025,.975],axis=0).T.tolist()}
for stage,groups in [("train",[j for x in f for j in x["train_runs"]]),("validation",[x["validation_run"] for x in f]),("test",[j for x in rs for j in x["test_runs"]])]:
 out[stage]={"runs":len(groups),"trials":sum(x["n_trials"] for x in groups),"accel_detected":sum(x["n_detected"] for x in groups),
       "no_candidate":sum(x["n_no_candidate"] for x in groups),"candidates":sum(x["n_candidates"] for x in groups),
       "positives":np.sum([x["positives"] for x in groups],axis=0).tolist(),
       "author_offset_audit_n":sum(x["author_offsets"]["n"] for x in groups),
       "author_offset_med_range_s":[min(x["author_offsets"]["median"] for x in groups if x["author_offsets"]["n"]),max(x["author_offsets"]["median"] for x in groups if x["author_offsets"]["n"])],
       "author_agreement_within_250ms":sum((x["author_offsets"]["within_250ms"] or 0)*x["author_offsets"]["n"] for x in groups)/max(1,sum(x["author_offsets"]["n"] for x in groups))}
print(json.dumps(out,indent=2))
