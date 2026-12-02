"""Figures of pdf/TRACE-CAG.tex, drawn from paper_numbers.json (written by paper_stats.py, the one source of the numbers)."""
import json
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


if __name__ == "__main__":
    f1_vs_tokens(HERE / "f1_vs_tokens.png")
    forest(HERE / "forest.png")
