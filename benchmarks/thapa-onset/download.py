import pathlib,hashlib,json,concurrent.futures,subprocess,sys
subs=(1,3,4,5,6,7)
day=int(sys.argv[1]);assert day in (1,2)
rows=[x for x in json.load(open("manifest.json")) if any(x["path"].startswith(f"sourcedata/sub-{s:02d}/ses-{day:02d}/eeg/") for s in subs) and x["path"].endswith(("_eeg.eeg","_eeg.vhdr","_events.tsv"))]
def run(x):
 p=pathlib.Path(x["path"]);p.parent.mkdir(parents=True,exist_ok=True)
 def valid(p):
  if not p.exists() or p.stat().st_size!=x["size"]:return False
  if x["checksum_algorithm"]=="sha256":return hashlib.sha256(p.read_bytes()).hexdigest()==x["checksum"]
  b=p.read_bytes();return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==x["checksum"]
 if valid(p):return
 t=p.with_name(p.name+".part")
 subprocess.run(["curl","-fsSL","--retry","3","--max-time","300",x["url"],"-o",str(t)],check=True)
 assert valid(t),str(p);t.replace(p)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as e:
 for i,_ in enumerate(e.map(run,rows),1):print(day,i,len(rows),flush=True)
