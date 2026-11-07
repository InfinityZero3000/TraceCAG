import json, gzip, sys
from pathlib import Path
ROOT=Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development"); R=ROOT/"reports/campaign/reports"
rows=[]
for f in ("final-n500-v3.json","hippo-reader-n500.json","cag-50-n500-v3.json"): rows+=json.load(open(R/f))["observations"]
rows+=json.load(gzip.open(ROOT/"writing_outputs/20261005_f1_literature_survey/data/fair-cag-n180.json.gz"))["observations"]
out={}
for m in sorted({r["mode"] for r in rows}):
    g=[r for r in rows if r["mode"]==m and not r.get("error")]
    u=sum(1 for r in g if str(r.get("answer","")).strip().lower() in ("unknown","unknown.","i don't know","")) 
    out[m]=(u,len(g),round(u/len(g),3))
print(json.dumps(out,indent=0))
m=json.load(open("metrics_710.json")); m["unknown"]=out; json.dump(m,open("metrics_710.json","w"),ensure_ascii=False,indent=1)
