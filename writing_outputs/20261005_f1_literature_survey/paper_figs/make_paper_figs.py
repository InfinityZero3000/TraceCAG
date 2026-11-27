"""Figures of pdf/TRACE-CAG.tex, drawn from muc_7_10_bo_sung/v7_numbers.json (the one source of the headline numbers)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
N = json.loads((HERE.parent / "muc_7_10_bo_sung" / "v7_numbers.json").read_text())
A, P = N["arms_n500"], N["paired"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
RED, BLUE, GREY = "#c62828", "#1f5fae", "#6b7280"

# (key, label, marker, colour, label offset in points)
ARMS = [
    ("trace_cag", "TRACE-CAG", "*", RED, (8, 4)),
    ("rag_top5_same_policy", "RAG top-5, same reader policy", "^", BLUE, (-4, 9)),
    ("long_context_same_policy", "Long-context 50, same policy", "^", "#b7791f", (-6, 9)),
    ("hipporag_forced", "HippoRAG 2, forced answer", "s", "#334155", (-8, -13)),
    ("recipe_own_forced", "HippoRAG 2 recipe, our retriever, forced", "s", "#2e7d32", (6, -10)),
    ("contriever_forced", "Contriever, forced", "s", "#7b4aa0", (6, -10)),
    ("rag_top5", "RAG top-5, recipe", "o", BLUE, (6, -9)),
    ("none", "Closed-book", "o", GREY, (6, -9)),
]


def f1_vs_tokens(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    for key, label, mk, col, _ in ARMS:
        a = A[key]
        solid = key not in ("rag_top5", "none")
        x = a["tokens"] + {"long_context_same_policy": -110, "hipporag_forced": 110}.get(key, 0)
        ax.errorbar(x, a["f1"], yerr=[[a["f1"] - a["f1_lo"]], [a["f1_hi"] - a["f1"]]], fmt=mk, color=col, label=label,
                    mfc=col if solid else "white", ms=9 if mk == "*" else 4.5, lw=0.9, capsize=1.8, zorder=3)
    ax.set_xlabel("Tokens per question (all provider calls)", fontsize=7)
    ax.set_ylabel("F1")
    ax.set_xlim(0, 7000)
    ax.set_ylim(0, 0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.8, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)


def forest(out: Path) -> None:
    rows = [
        ("RAG top-5, same reader policy", P["rag_top5_same_policy"]),
        ("Long-context 50, same policy", P["long_context_same_policy"]),
        ("HippoRAG 2, forced answer", P["hipporag_forced"]),
        ("HippoRAG 2 recipe, our retriever, forced", P["recipe_own_forced"]),
        ("RAG top-5, same policy, other 500 questions", N["replication"]["other_half_500"]),
    ]
    fig, ax = plt.subplots(figsize=(3.45, 1.7))
    for i, (label, d) in enumerate(rows):
        y, f = len(rows) - 1 - i, d["f1"]
        sig = f["lo"] > 0
        ax.errorbar(f["delta"], y, xerr=[[f["delta"] - f["lo"]], [f["hi"] - f["delta"]]], fmt="o", color=RED if sig else "#334155",
                    mfc=RED if sig else "white", ms=4, lw=1, capsize=2)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6)
    ax.set_xlim(-0.05, 0.2)
    ax.set_xlabel(r"$\Delta$F1, TRACE-CAG minus comparison (95% CI)", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    f1_vs_tokens(HERE / "f1_vs_tokens.png")
    forest(HERE / "forest.png")
