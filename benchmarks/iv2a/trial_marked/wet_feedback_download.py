import json,pathlib,hashlib,subprocess,concurrent.futures
a=[x for x in json.load(open("wet-manifest.json")) if x["path"].endswith("E.mat")]
def run(x):
 p=pathlib.Path(x["path"]);p.parent.mkdir(exist_ok=True)
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==x["checksum"]:return
 tmp=p.with_suffix(".part")
 subprocess.run(["curl","-fsSL","--retry","2","--max-time","180","https://lampz.tugraz.at/~bci/database/004-2014/"+p.name,"-o",str(tmp)],check=True)
 assert tmp.stat().st_size==x["size"] and hashlib.sha256(tmp.read_bytes()).hexdigest()==x["checksum"]
 tmp.replace(p)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as e:
 for i,_ in enumerate(e.map(run,a),1):print("wet",i,len(a),flush=True)
