"""Figures of pdf/TRACE-CAG.tex, drawn from paper_numbers.json (written by paper_stats.py, the one source of the numbers)."""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
N = json.loads((HERE / "paper_numbers.json").read_text())
A, P = N["arms"], N["paired"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
RED, BLUE, GREY = "#c62828", "#1f5fae", "#6b7280"

# (key, label, marker, colour); hollow markers = published recipe
ARMS = [
    ("system", "TRACE-CAG (L2, cache off)", "*", RED),
    ("rag_same", "RAG-5 (S)", "^", BLUE),
    ("cag_same", "LC-50 (S)", "^", "#b7791f"),
    ("hippo_forced", "HippoRAG 2 (F)", "s", "#334155"),
    ("ours_forced", "Hybrid-RAG (F)", "s", "#2e7d32"),
    ("contriever_forced", "Contriever-RAG (F)", "s", "#7b4aa0"),
    ("rag_ref", "RAG-5 (R)", "o", BLUE),
    ("closed_recipe", "Closed-book (R)", "o", GREY),
]
HOLLOW = {"rag_ref", "closed_recipe"}
NUDGE = {"cag_same": -110, "hippo_forced": 110}  # the two arms sit 17 tokens apart


def f1_vs_tokens(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    for key, label, mk, col in ARMS:
        a = A[key]
        ax.errorbar(a["tokens"] + NUDGE.get(key, 0), a["f1"], yerr=[[a["f1"] - a["f1_lo"]], [a["f1_hi"] - a["f1"]]], fmt=mk, color=col,
                    label=label, mfc="white" if key in HOLLOW else col, ms=9 if mk == "*" else 4.5, lw=0.9, capsize=1.8, zorder=3)
    front = sorted((A[k]["tokens"], A[k]["f1"]) for k in ("rag_ref", "rag_same", "system"))
    ax.plot(*zip(*front), ls="--", lw=0.7, color=GREY, zorder=1)
    ax.text(1400, 0.29, "Pareto frontier", fontsize=6, color=GREY)
    ax.set_xlabel("Tokens per question (all provider calls)", fontsize=7)
    ax.set_ylabel("F1")
    ax.set_xlim(0, 7000)
    ax.set_ylim(0, 0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.8, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)


def forest(out: Path) -> None:
    rows = [
        ("RAG-5 (S)", P["rag_same"]),
        ("RAG-5 (S), disjoint 500", N["replication"]),
        ("LC-50 (S)", P["cag_same"]),
        ("HippoRAG 2 (F)", P["hippo_forced"]),
        ("Hybrid-RAG (F)", P["ours_forced"]),
        ("Contriever-RAG (F)", P["contriever_forced"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
    for ax, metric, title in zip(axes, ("f1", "em"), (r"$\Delta$F1", r"$\Delta$EM")):
        for i, (_, d) in enumerate(rows):
            y, m = len(rows) - 1 - i, d[metric]
            sig = m["lo"] > 0
            ax.errorbar(m["delta"], y, xerr=[[m["delta"] - m["lo"]], [m["hi"] - m["delta"]]], fmt="o", color=RED if sig else "#334155",
                        mfc=RED if sig else "white", ms=3.5, lw=1, capsize=2)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlim(-0.05, 0.23)
        ax.set_title(title, fontsize=7, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows][::-1], fontsize=6)
    fig.supxlabel("TRACE-CAG minus comparison (95% paired bootstrap CI)", fontsize=6.5, y=-0.08)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)


def ladder(out: Path) -> None:
    steps = N["ladder"]
    names = ["RAG-5", "+IRCoT", "+reasoning", "+committed", "+bridge"]
    cols = [GREY, BLUE, "#7b4aa0", "#7b4aa0", BLUE]  # blue: retrieval, purple: reader policy
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    x = range(len(steps))
    f1 = [s["f1"] for s in steps]
    ax.bar(x, f1, width=0.62, color=cols, alpha=0.85, edgecolor="black", linewidth=0.4,
           yerr=[[s["f1"] - s["f1_lo"] for s in steps], [s["f1_hi"] - s["f1"] for s in steps]], error_kw=dict(lw=0.7, capsize=2))
    for i, s in enumerate(steps[1:], 1):
        ax.text(i, 0.03, f"+{s['delta']:.3f}", ha="center", fontsize=6, color="white", fontweight="bold")
    ax.set_ylabel("F1 (95% CI)")
    ax.set_ylim(0, 0.75)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=6)
    ax.spines[["top"]].set_visible(False)
    ax2 = ax.twinx()
    ax2.plot(list(x), [s["tokens"] for s in steps], "k--o", ms=3, lw=0.8)
    ax2.set_ylabel("tokens per question (dashed)", fontsize=7)
    ax2.set_ylim(0, 2600)
    ax2.spines[["top"]].set_visible(False)
    ax2.tick_params(labelsize=6)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)


def drift_decisions(out: Path) -> None:
    types = [("exact", "exact repeat"), ("surface", "surface"), ("paraphrase", "paraphrase"),
             ("intent", "intent"), ("profile", "profile / level"), ("evidence", "evidence"), ("relation", "relation")]
    seg = [("reuse", "reuse", "#2e7d32"), ("patch", "patch", "#a5d6a7"), ("full", "full (L2)", "#e5e7eb"), ("error", "provider error", "white")]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    for ax, (variant, title) in zip(axes, (("l0_l1_no_certificate", "L0+L1, no certificate"), ("tracecag_cached", "full controller"))):
        by = N["drift"][variant]["by_type"]
        for row, (k, _) in enumerate(types):
            c = by[k]
            n = sum(c[s] for s, _, _ in seg)
            left = 0.0
            for s, lab, col in seg:
                w = c[s] / n
                ax.barh(len(types) - 1 - row, w, left=left, color=col, edgecolor="black", linewidth=0.3,
                        hatch="////" if s == "error" else None, label=lab if row == 0 else None)
                left += w
        ax.set_title(title, fontsize=7, pad=2)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", ".5", "1"])
        ax.tick_params(labelsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(3.5, color="black", lw=0.5, ls=":")
    by = N["drift"]["tracecag_cached"]["by_type"]
    axes[0].set_yticks(range(len(types)))
    labels = [f"{lab} ({sum(by[k][s] for s, _, _ in seg)})" for k, lab in types][::-1]
    axes[0].set_yticklabels(labels, fontsize=6)
    for t, (k, _) in zip(axes[0].get_yticklabels(), types[::-1]):
        t.set_color(RED if by[k]["label"] == "unsafe" else "black")
    fig.supxlabel("share of variants of the drift type", fontsize=6.5, y=-0.03)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.55, -0.08), ncol=4, fontsize=5.8, frameon=False, handlelength=1.2)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)


def breakeven(out: Path) -> None:
    cold, warm = N["cache"]["cold"]["tokens"], N["cache"]["warm"]["tokens"]
    rag, hyb = A["rag_same"]["tokens"], A["ours_forced"]["tokens"]
    h_star = (cold - rag) / (cold - warm)
    z, k, n = 1.96, 1, 53  # deployed tutor, 2026-11-30: 1 repeat among 53 questions (Threats to validity)
    p = k / n
    wilson_hi = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    ax.axvspan(0, wilson_hi, color="#fde68a", alpha=0.6, lw=0)
    ax.text(wilson_hi / 2, 300, f"deployed\ntutor\n(≤{wilson_hi:.0%})", ha="center", fontsize=5.5, color="#92400e")
    ax.plot([0, 1], [cold, warm], color=RED, lw=1.4, label="TRACE-CAG, expected per request")
    ax.axhline(rag, color=BLUE, lw=0.9, ls="--", label="RAG-5 (S), no cache")
    ax.axhline(hyb, color="#2e7d32", lw=0.9, ls=":", label="Hybrid-RAG (F), no cache")
    ax.plot([h_star], [rag], "ko", ms=3.5)
    ax.annotate(f"break-even at {h_star:.0%} hits", xy=(h_star, rag), xytext=(h_star + 0.08, rag + 600), fontsize=6,
                arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.text(0.99, 3170, "HippoRAG 2 (F), LC-50 (S): ≈6.1k, off the scale", ha="right", va="top", fontsize=5.5, color=GREY)
    ax.set_xlabel("share of requests served from cache (repeat rate)", fontsize=7)
    ax.set_ylabel("tokens per request")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3500)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.tick_params(labelsize=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=5.6, frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    f1_vs_tokens(HERE / "f1_vs_tokens.png")
    forest(HERE / "forest.png")
    ladder(HERE / "ladder.png")
    drift_decisions(HERE / "drift_decisions.png")
    breakeven(HERE / "breakeven.png")
