import json, gzip, statistics as st, sys
from pathlib import Path
ROOT=Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development"); sys.path.insert(0,str(ROOT.parent)); sys.path.insert(0,str(ROOT))
from benchmark.tracecag_bench.reporting.paired import _per_question
R=ROOT/"reports/campaign/reports"
main=json.load(open(R/"final-n500-v3.json"))["observations"]+json.load(open(R/"hippo-reader-n500.json"))["observations"]
fair=json.load(gzip.open(ROOT/"writing_outputs/20261005_f1_literature_survey/data/fair-cag-n180.json.gz"))["observations"]
S=_per_question(main)["rag_topk_ircot_think_guess_cx"]; H=_per_question(main)["hipporag_forced"]; C=_per_question(fair)["cag_longcontext_think_guess"]
for name,X in (("hipporag_forced",H),("fair_cag180",C)):
    ids=sorted(set(S)&set(X)); d=[S[i]-X[i] for i in ids]
    ties=sum(1 for x in d if abs(x)<1e-12)
    sd=st.pstdev(d) if False else st.stdev(d)
    print(name,"n",len(ids),"mean",round(sum(d)/len(d),4),"sd",round(sd,3),"ties",ties,"half-width 1.96*sd/sqrt(n)",round(1.96*sd/len(d)**.5,4))
    for n in (500,1000):
        print("  half-width at n=",n, round(1.96*sd/n**.5,4))
    m=sum(d)/len(d); print("  n needed for CI lower bound=0 if true delta stays", round((1.96*sd/m)**2))
