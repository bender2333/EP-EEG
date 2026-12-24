import json,pathlib,hashlib,subprocess,concurrent.futures,sys
mode=sys.argv[1]
assert mode in ("train","test")
a=[x for x in json.load(open("shin-manifest.json")) if x["path"].endswith(".dat") and x["path"].startswith("sourcedata/S")]
held={"BW120.dat","CV350.dat","NT48.dat"}
a=[x for x in a if (pathlib.Path(x["path"]).name in held)==(mode=="test")]
def run(x):
 p=pathlib.Path(x["path"])
 def ok(f):return f.exists() and f.stat().st_size==x["size"] and hashlib.sha256(f.read_bytes()).hexdigest()==x["checksum"]
 if ok(p): return
 p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(".part")
 subprocess.run(["curl","-fsSL","--retry","2","--max-time","240",x["url"],"-o",str(temp)],check=True)
 assert ok(temp),str(temp);temp.replace(p)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:
 for i,_ in enumerate(e.map(run,a),1): print(mode,i,len(a),flush=True)
