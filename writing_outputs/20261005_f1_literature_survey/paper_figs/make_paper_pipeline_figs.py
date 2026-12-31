"""Pipeline diagrams of pdf/TRACE-CAG.tex, in English, reusing the helpers of docs/figures/make_tracecag_figures_DejaVu_Sans.py.

Labels follow the code (api/services/trace_cag/graph.py, edges.py, nodes_v2.py, l1_state_cache.py, tracecag_benchmark/tracecag/pcc.py);
the per-block F1 gains in the reconstruction figure come from paper_numbers.json["ladder"] (paper_stats.py).
Canvas inches are close to print size: a full-width figure is drawn 11 in wide and printed at 7.1 in, a column figure 5.4 in -> 3.45 in.

    ../venv/bin/python writing_outputs/20261005_f1_literature_survey/paper_figs/make_paper_pipeline_figs.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "docs" / "figures"))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from make_tracecag_figures_DejaVu_Sans import MUTED, STYLE, TEXT, arrow, box  # noqa: E402

N = json.loads((HERE / "paper_numbers.json").read_text())
TS, BS = 10.5, 9.0  # title / body font size on the canvas


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=300)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def panel(ax, x, y, w, h, head):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor="#FAFAFA", edgecolor=STYLE["note"][1], linewidth=1.0, zorder=0))
    ax.text(x + 0.15, y + h - 0.12, head, ha="left", va="top", fontsize=TS, fontweight="bold", color=TEXT)


def b(ax, x, y, w, h, title, body="", kind="node", dashed=False):
    return box(ax, x, y, w, h, title, body, kind=kind, dashed=dashed, title_size=TS, body_size=BS)


def L(r): return (r[0], r[1] + r[3] / 2)
def R(r): return (r[0] + r[2], r[1] + r[3] / 2)
def T(r, dx=0.0): return (r[0] + r[2] / 2 + dx, r[1] + r[3])
def B(r, dx=0.0): return (r[0] + r[2] / 2 + dx, r[1])


def save(fig, name):
    path = HERE / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    return path


def architecture():
    fig, ax = canvas(11.6, 6.3)
    panel(ax, 0.1, 0.1, 3.55, 6.1, "TRACE Gate (controller)")
    req = b(ax, 0.3, 4.7, 3.15, 1.05, "request q + state P", "level, intent, profile epoch,\npolicy / KG versions, user scope", "store")
    l0 = b(ax, 0.3, 3.6, 3.15, 0.85, "L0 exact key", "MD5(normalized q ‖ level ‖ scope)", "gate")
    l1 = b(ax, 0.3, 2.3, 3.15, 1.05, "L1 concept-state bucket", "intent + level + concept\nneighborhood → ≤ K candidates", "gate")
    dec = b(ax, 0.3, 1.2, 3.15, 0.85, "certified decision (Fig. 2)", "PCC → snapshot → SCAR-L1 ρ", "gate")
    srv = b(ax, 0.3, 0.2, 1.75, 0.85, "reuse / patch", "0 LLM calls", "reuse")
    arrow(ax, B(req), T(l0))
    arrow(ax, B(l0), T(l1), "miss", label_dx=0.3)
    arrow(ax, (l0[0] + 0.12, l0[1]), (dec[0] + 0.12, dec[1] + dec[3]), "hit", rad=0.25, label_dx=-0.18, color=STYLE["reuse"][1])
    arrow(ax, B(l1), T(dec))
    arrow(ax, B(dec, -0.7), T(srv), color=STYLE["reuse"][1])
    ax.text(2.3, 0.6, "answer +\ndecision trace", fontsize=BS, color=MUTED, va="center")

    panel(ax, 3.85, 0.1, 3.75, 6.1, "L2 reconstruction (decision = full)")
    ax.text(4.0, 5.68, "tutoring path (production)", fontsize=BS, style="italic", color=MUTED)
    kgd = b(ax, 4.0, 4.45, 3.45, 1.05, "kg_diagnose", "KG expand ∥ diagnose ∥ graph extract\n(asyncio.gather) + learner-state overlay")
    rte = b(ax, 4.0, 3.4, 3.45, 0.85, "route", "clarify | native-lang. adapter | retrieve")
    gen = b(ax, 4.0, 2.4, 3.45, 0.85, "retrieve → generate", "budgeted KG + vector evidence, LLM", "llm")
    arrow(ax, B(kgd), T(rte))
    arrow(ax, B(rte), T(gen))
    ax.plot([3.95, 7.5], [2.27, 2.27], ls=(0, (3, 3)), lw=0.9, color=STYLE["note"][1])
    ax.text(4.0, 2.17, "multi-hop QA path (benchmark, Fig. 3)", fontsize=BS, style="italic", color=MUTED, va="top")
    hyb = b(ax, 4.0, 0.98, 3.45, 0.85, "hybrid retriever", "BM25 + dense, RRF, cross-encoder")
    rdr = b(ax, 4.0, 0.2, 3.45, 0.6, "IRCoT bridge → reader", kind="llm")
    arrow(ax, B(hyb), T(rdr))
    arrow(ax, R(dec), (3.95, dec[1] + dec[3] / 2), "full", color=STYLE["full"][1], label_pos=0.5, label_dy=0.22)
    for target, ang in ((4.95, 90), (hyb[1] + hyb[3] / 2, -90)):
        ax.annotate("", xy=(4.0, target), xytext=(3.95, dec[1] + dec[3] / 2),
                    arrowprops=dict(arrowstyle="-|>", color=STYLE["full"][1], lw=1.4,
                                    connectionstyle=f"angle,angleA={ang},angleB=180,rad=0"))

    panel(ax, 7.8, 0.1, 3.7, 6.1, "Certified cache store")
    ax.text(7.95, 5.68, "read by the L0 and L1 lookups", fontsize=BS, style="italic", color=MUTED)
    qg = b(ax, 7.95, 2.0, 1.55, 1.6, "quality gate", "not empty,\nunknown or a\nrefusal; ≤ 32\nwords; supported", "gate")
    art = b(ax, 9.7, 3.25, 1.65, 2.25, "artifact + κ",
            "state dimensions\ndeps (k, v, req)\npatch slots\nfact, provenance\nhashes", "store")
    rev = b(ax, 9.7, 1.65, 1.65, 1.25, "reverse index", "k → dependents", "store")
    evt = b(ax, 9.7, 0.2, 1.65, 1.15, "k changes", "evict its\ndependents only", "full", dashed=True)
    arrow(ax, R(gen), L(qg), "write", label_pos=0.5, label_dy=0.17)
    arrow(ax, R(rdr), B(qg), rad=0.3)
    arrow(ax, T(qg), L(art), "κ + edges", rad=-0.3, label_pos=0.45, label_dx=-0.2, label_dy=0.1)
    arrow(ax, T(evt), B(rev))
    arrow(ax, T(rev), B(art), "evict", label_dx=0.35)
    return save(fig, "architecture.png")


def certified_decision():
    fig, ax = canvas(5.4, 7.6)
    x, w, fx, fw = 0.15, 3.35, 3.95, 1.4
    cand = b(ax, x, 6.55, w, 0.85, "candidate e with κ", "from the L0 key or an L1 bucket", "store")
    pcc = b(ax, x, 5.25, w, 1.05, "PCC hard gate", "every required dimension\npresent and equal", "gate")
    exp = b(ax, x, 4.15, w, 0.85, "fresh, $J_C \\geq 0.5$", "TTL and concept overlap", "gate")
    snap = b(ax, x, 3.05, w, 0.85, "dependency snapshot", "τ(k) = v for every required k", "gate")
    rho = b(ax, x, 1.75, w, 1.05, "SCAR-L1 risk ρ", "intent, concept, relation,\nevidence, age / version", "gate")
    reuse = b(ax, x, 0.15, 1.55, 1.35, "reuse", "same normalized\nquery, ρ ≤ 0.25", "reuse")
    patch = b(ax, x + 1.8, 0.15, 1.55, 1.35, "patch", "ρ ≤ 0.55, slot\ndeclared, hashes\nunchanged", "reuse")
    full = b(ax, fx, 0.15, fw, 7.25, "full → L2", " ", "full")
    reasons = [(pcc, "mismatch:<dim>\nmissing_required"), (exp, "expired or\nlow overlap"), (snap, "snapshot_changed"), (rho, "ρ > 0.55, or\npatch postcon-\ndition fails")]
    for r, why in reasons:
        arrow(ax, R(r), (fx, r[1] + r[3] / 2), color=STYLE["full"][1])
        ax.text(fx + fw / 2, r[1] + r[3] / 2, why, ha="center", va="center", fontsize=BS - 0.5, color=MUTED, linespacing=1.2)
    for a, c in ((cand, pcc), (pcc, exp), (exp, snap), (snap, rho)):
        arrow(ax, B(a), T(c))
    arrow(ax, B(rho, -0.9), T(reuse), color=STYLE["reuse"][1])
    arrow(ax, B(rho, 0.9), T(patch), color=STYLE["reuse"][1])
    ax.text(fx + fw / 2, 0.8, "reason code,\nlayer and ρ\nare recorded", ha="center", va="center", fontsize=BS - 0.5, color=MUTED)
    return save(fig, "certified_decision.png")


def reconstruction():
    d = {s["mode"]: s for s in N["ladder"]}
    gain = lambda m: f"+{d[m]['delta']:.3f} F1"  # noqa: E731
    fig, ax = canvas(11.0, 4.1)
    y1 = 2.85
    q = b(ax, 0.1, y1, 1.1, 1.05, "question", kind="store")
    bm = b(ax, 1.5, y1 + 0.55, 1.65, 0.55, "BM25 Okapi")
    dn = b(ax, 1.5, y1 - 0.05, 1.65, 0.55, "dense MiniLM")
    rrf = b(ax, 3.45, y1, 1.4, 1.05, "RRF, k = 60", "top 50")
    ce = b(ax, 5.15, y1, 2.1, 1.05, "cross-encoder", "MS MARCO MiniLM\nreranks the 50")
    win = b(ax, 7.55, y1, 1.3, 1.05, "window", "first 5")
    corp = b(ax, 9.25, y1, 1.65, 1.05, "corpus", "11,655 passages", "store")
    arrow(ax, R(q), L(bm), rad=-0.1)
    arrow(ax, R(q), L(dn), rad=0.1)
    arrow(ax, R(bm), (rrf[0], rrf[1] + 0.75))
    arrow(ax, R(dn), (rrf[0], rrf[1] + 0.25))
    arrow(ax, R(rrf), L(ce))
    arrow(ax, R(ce), L(win))

    y2 = 0.85
    ent = b(ax, 7.3, y2, 2.3, 1.1, "① bridge entity", "one bounded LLM call\nreads the window", "llm")
    srch = b(ax, 4.68, y2, 2.45, 1.1, "② corpus-wide search", "entity alone, k = 2,\nskips passages in context")
    con = b(ax, 2.45, y2, 2.05, 1.1, "③ bridge contract", "anchor ∧ bridge doc,\nadmits ≤ 2 passages", "gate")
    rdr = b(ax, 0.1, y2, 2.1, 1.1, "reader", "window + bridge;\nreasoning, commits", "llm")
    arrow(ax, B(win), T(ent, -0.55), "5 passages", label_dx=-0.75)
    arrow(ax, L(ent), R(srch))
    arrow(ax, L(srch), R(con))
    arrow(ax, L(con), R(rdr))
    arrow(ax, B(corp, -0.3), T(srch, 0.75), dashed=True, color=STYLE["store"][1], rad=-0.12)

    gains = [(ent, f"IRCoT {gain('rag_topk_ircot')}"),
             (srch, f"corpus-wide: {gain('rag_topk_ircot_think_guess_cx')}"),
             (rdr, f"reasoning {gain('rag_topk_ircot_think')}\ncommitted {gain('rag_topk_ircot_think_guess')}")]
    for r, txt in gains:
        ax.text(r[0] + r[2] / 2, r[1] - 0.1, txt, ha="center", va="top", fontsize=BS - 0.5, color=STYLE["full"][1], linespacing=1.2)
    ax.text(10.95, y2 + 0.55, "red: ΔF1 of\nthe step, one\nfield changed,\nn = 200", ha="right", va="center", fontsize=BS - 0.5,
            color=MUTED, linespacing=1.2)
    return save(fig, "reconstruction.png")


if __name__ == "__main__":
    for make in (architecture, certified_decision, reconstruction):
        p = make()
        assert p.stat().st_size > 30_000, f"{p.name} was not rendered"
        print("wrote", p.name, p.stat().st_size // 1024, "KB")
