"""Does a step-level reliability signal discriminate on OUR data?

Step-wise Selection (Xu, Murayama, Izumi, Trans. JSAI 2025) keeps only the
top-1/3 of (sub-question, sub-answer) pairs ranked by |W_q n W_e| / |W_q| --
lexical overlap of the sub-question with its chosen evidence. That only pays
off if the score actually separates good steps from bad ones here. Measured
before any LLM call is spent on multiple chains.
"""
import json, re, statistics
from collections import Counter

LOG = "hop_log_1791015215_500.jsonl"


def norm(s):
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    overlap = sum((Counter(p) & Counter(g)).values())
    if not overlap:
        return 0.0
    pr, rc = overlap / len(p), overlap / len(g)
    return 2 * pr * rc / (pr + rc)


def score(hop):
    """Reliability proxy: sub-question words covered by the evidence titles.

    The log kept titles, not passage text, so this is the weak form of the
    published score -- it can only under-state the signal, never invent one.
    """
    wq = set(norm(hop["subq"]).split())
    we = set(norm(" ".join(hop.get("evidence_titles") or [])).split())
    return len(wq & we) / len(wq) if wq else 0.0


rows = [json.loads(l) for l in open(LOG) if l.strip()]
rows = [r for r in rows if r.get("final") and r.get("hop1") and r.get("hop2")]
for r in rows:
    golds = [r["gold"]] + list(r.get("gold_aliases") or [])
    r["_f1"] = max(f1(r["final"], g) for g in golds)
    r["_s1"], r["_s2"] = score(r["hop1"]), score(r["hop2"])
    r["_smin"] = min(r["_s1"], r["_s2"])

print(f"n = {len(rows)}   mean F1 = {statistics.mean(r['_f1'] for r in rows):.4f}\n")

for name, flag in [("hop1.verified", lambda r: r["hop1"].get("verified")),
                   ("hop2.verified", lambda r: r["hop2"].get("verified")),
                   ("both verified", lambda r: r["hop1"].get("verified") and r["hop2"].get("verified"))]:
    yes = [r["_f1"] for r in rows if flag(r)]
    no = [r["_f1"] for r in rows if not flag(r)]
    m_yes = statistics.mean(yes) if yes else float("nan")
    m_no = statistics.mean(no) if no else float("nan")
    print(f"{name:16s} true n={len(yes):3d} F1={m_yes:.4f} | false n={len(no):3d} F1={m_no:.4f} | gap={m_yes-m_no:+.4f}")

print()
# Terciles of the lexical reliability score, as the paper slices them.
ordered = sorted(rows, key=lambda r: r["_smin"])
third = len(ordered) // 3
for label, part in [("bottom 1/3", ordered[:third]), ("middle 1/3", ordered[third:2*third]), ("top 1/3", ordered[2*third:])]:
    print(f"min(score) {label}: n={len(part):3d}  F1={statistics.mean(r['_f1'] for r in part):.4f}  "
          f"score range [{part[0]['_smin']:.2f}, {part[-1]['_smin']:.2f}]")

print()
hi = [r["_f1"] for r in rows if r["_smin"] >= 0.5]
lo = [r["_f1"] for r in rows if r["_smin"] < 0.5]
print(f"score>=0.50  n={len(hi):3d} F1={statistics.mean(hi):.4f}")
print(f"score< 0.50  n={len(lo):3d} F1={statistics.mean(lo):.4f}")
print(f"separation   {statistics.mean(hi)-statistics.mean(lo):+.4f}")
assert len(rows) > 400
