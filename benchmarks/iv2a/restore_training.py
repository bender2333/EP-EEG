"""Restore versioned checkpoints into a stopped benchmark queue, never overwriting newer work."""
import hashlib, io, json, os, re, sys, tarfile
from pathlib import Path
from snapshot_training import read
def restore(archive, output):
    output=Path(output)
    with tarfile.open(archive,"r:gz") as t:
        data=json.load(t.extractfile("manifest.json"))
        assert data["branch"]=="ep-eeg/tcformer-atcnet-repro"
        for job, m in data["jobs"].items():
            assert re.fullmatch(r"(archived|matched)-(TCFormer|ATCNet)-A0[1-9]-s[0-4]\.recovery",job)
            if (output/(job.removesuffix(".recovery")+".json")).is_file(): continue
            b=t.extractfile(job+"/last.ckpt").read()
            assert hashlib.sha256(b).hexdigest()==m["sha256"]
            restored=read(b)
            assert (restored["epoch"],restored["global_step"])==(m["epoch"],m["step"])
            p=output/job/"last.ckpt"
            if p.exists():
                try:
                    live=read(p.read_bytes())
                    if (live["epoch"],live["global_step"]) >= (m["epoch"],m["step"]): continue
                except (OSError, RuntimeError, EOFError): pass
            p.parent.mkdir(parents=True,exist_ok=True)
            tmp=p.with_suffix(".restore")
            with tmp.open("xb") as f: f.write(b)
            os.replace(tmp,p)
            print(job,m["epoch"])
if __name__=="__main__":
    restore(sys.argv[1],sys.argv[2])
