"""Run the isolated 24-case smoke suite without reading legacy outputs."""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DEFAULT_METHODS = ("l2_only", "exact_cache", "lexical_overlap_cache", "state_semantic_cache",
                   "trace_no_pcc", "trace_no_graph_scope", "trace_no_scar", "full_tracecag",
                   "version_aware_cache")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--out-dir",type=Path,default=ROOT/"results/clean_v2_24")
    p.add_argument("--include-embedding",action="store_true"); a=p.parse_args(); a.out_dir.mkdir(parents=True,exist_ok=True)
    methods=list(DEFAULT_METHODS) + (["embedding_cache"] if a.include_embedding else [])
    status={"suite":"driftbench_v2_24","expected_cases":24,"methods":{}}
    for method in methods:
        out=a.out_dir/f"{method}.jsonl"
        command=[sys.executable,"-m","eval.run_benchmark","--method",method,"--test",str(ROOT/"data/driftbench_v2/cert_clusters_test.jsonl"),"--out",str(out)]
        completed=subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
        status["methods"][method]={"status":"passed" if completed.returncode==0 else "failed",
                                   "returncode":completed.returncode,"error":completed.stderr[-1000:] or None}
        if completed.returncode: break
    (a.out_dir/"suite_status.json").write_text(json.dumps(status,indent=2)+"\n")
    if any(x["status"]=="failed" for x in status["methods"].values()): raise SystemExit(1)

if __name__ == "__main__": main()
