"""Exploratory threshold sweep; not a calibration claim."""
import argparse, json
from pathlib import Path
from eval.metrics import compute_metrics
from eval.run_benchmark import run_on_clusters

def sweep(clusters, reuse=(0.03, 0.07, 0.10, 0.15), patch=(0.25, 0.40, 0.55)):
    return [{"tau_reuse": tr, "tau_patch": tp, "exploratory": True,
             "metrics": compute_metrics(run_on_clusters(clusters, "full_tracecag", tr, tp))}
            for tr in reuse for tp in patch if tr < tp]

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--test",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); cs=[json.loads(x) for x in a.test.read_text().splitlines() if x.strip()]
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(sweep(cs),indent=2)+"\n")
