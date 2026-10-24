"""Figures for the TRACE-CAG retrieval/reader decoupling study. All numbers are
measured values reported in the paper; nothing here is illustrative."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
C = {"flat": "#9aa0a6", "mem": "#e8710a", "graph": "#1a73e8", "accent": "#188038", "bad": "#d93025"}


def fig_graphical_abstract():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    ax = axes[0]
    b = [3, 4, 5, 6, 7, 8, 9, 10]
    ax.plot(b, [15.6,20.3,32.8,43.8,48.4,57.8,76.6,100], "o-", color=C["flat"], label="Lexical")
    ax.plot(b, [51.6,59.4,71.9,76.6,81.2,89.1,90.6,100], "s-", color=C["mem"], label="PPR (HippoRAG)")
    ax.plot(b, [50.0,54.7,62.5,68.8,71.9,76.6,81.2,100], "^-", color=C["graph"], label="Bridge graph")
    ax.axvline(10, color=C["bad"], ls="--", lw=1)
    ax.text(9.85, 30, "pool exhausted\nall rankers tie", ha="right", fontsize=7, color=C["bad"])
    ax.set(xlabel="context budget (passages)", ylabel="all-support @ budget (%)",
           title="1. A saturated budget hides\n    every ranking difference")
    ax.legend(fontsize=7, loc="upper left")

    ax = axes[1]
    x = np.arange(2)
    ax.bar(x - 0.2, [36.7, 53.1], 0.4, color=C["mem"], label="PPR baseline")
    ax.bar(x + 0.2, [62.7, 54.9], 0.4, color=C["graph"], label="Bridge graph (tuned)")
    ax.annotate("", xy=(-0.2, 37.5), xytext=(0.2, 62.2),
                arrowprops=dict(arrowstyle="<->", color=C["accent"], lw=1.4))
    ax.text(0.12, 48, "+26.0 pts", ha="left", color=C["accent"], fontsize=8.5, fontweight="bold")
    ax.text(1.0, 60, "+1.8 pts (n.s.)", ha="center", color=C["bad"], fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["all-support@5", "token F1"])
    ax.set(ylabel="%", ylim=(0, 88), title="2. Retrieval gains do not\n    reach the answer")
    ax.legend(fontsize=7, loc="upper center", ncol=1, framealpha=0.95)

    ax = axes[2]
    ax.bar(["answer\nin context", "answer\nabsent"], [61.3, 30.0], color=[C["graph"], C["flat"]])
    ax.axhline(40.9, color=C["bad"], ls="--", lw=1.2)
    ax.text(1.42, 42.5, "parametric floor\n(baselines, no evidence)", ha="right", fontsize=7, color=C["bad"])
    ax.text(-0.42, 63.5, "38.7% wrong with\nthe answer in hand", fontsize=7, color=C["accent"])
    ax.set(ylabel="exact match (%)", ylim=(0, 78), title="3. The reader, not the retriever,\n    is now the bottleneck")
    fig.suptitle("Where a graph retriever's gains are lost: MuSiQue, n=150, qwen3.8-27b", y=1.06, fontsize=10.5)
    fig.savefig(OUT / "fig1_graphical_abstract.png"); plt.close(fig)


def fig_budget_sweep():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), sharey=True)
    data = {
        "HotpotQA (n=64)": ([15.6,20.3,32.8,43.8,48.4,57.8,76.6,100],
                            [51.6,59.4,71.9,76.6,81.2,89.1,90.6,100],
                            [50.0,54.7,62.5,68.8,71.9,76.6,81.2,100]),
        "2WikiMultiHopQA (n=64)": ([18.8,26.6,39.1,51.6,62.5,67.2,79.7,100],
                                   [59.4,71.9,73.4,82.8,85.9,89.1,93.8,100],
                                   [53.1,60.9,67.2,73.4,76.6,82.8,87.5,100]),
    }
    b = [3,4,5,6,7,8,9,10]
    for ax, (name, (f, m, g)) in zip(axes, data.items()):
        ax.plot(b, f, "o-", color=C["flat"], label="Lexical (CAG)")
        ax.plot(b, m, "s-", color=C["mem"], label="PPR (HippoRAG proxy)")
        ax.plot(b, g, "^-", color=C["graph"], label="Bridge graph (TRACE-CAG)")
        ax.axvspan(9.5, 10.5, color=C["bad"], alpha=0.12)
        ax.set(xlabel="context budget", title=name)
    axes[0].set_ylabel("all-support @ budget (%)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Ranker separation exists only below the pool size (pool = 10)", y=1.02, fontsize=10)
    fig.savefig(OUT / "fig2_budget_sweep.png"); plt.close(fig)


def fig_weight_sensitivity():
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    gw = [0.18, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0, 20.0, 50.0]
    mus = [37.2, 46.3, 53.7, 56.3, 55.4, 58.0, 58.9, 57.6, 57.1, 56.3, 56.3]
    ax.semilogx(gw, mus, "o-", color=C["graph"])
    ax.axvline(0.18, color=C["bad"], ls="--", lw=1.2)
    ax.text(0.2, 40, "shipped default 0.18", fontsize=7.5, color=C["bad"])
    ax.axhline(43.3, color=C["mem"], ls=":", lw=1.4)
    ax.text(12, 44.3, "PPR baseline", fontsize=7.5, color=C["mem"])
    ax.axvspan(2.5, 6, color=C["accent"], alpha=0.12)
    ax.text(3.6, 30, "plateau", fontsize=7.5, color=C["accent"], ha="center")
    ax.set(xlabel=r"graph-signal weight $\lambda_g$ (log scale)",
           ylabel="answer-in-context @5 (%)",
           title="MuSiQue dev: the graph signal was underweighted 17-fold")
    fig.savefig(OUT / "fig3_weight_sensitivity.png"); plt.close(fig)


def fig_decomposition():
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    modes = ["Lexical\n(CAG)", "PPR\n(HippoRAG)", "Bridge graph\n(TRACE-CAG)"]
    have = np.array([32.0, 36.0, 53.3]); em_have = np.array([62.5, 57.4, 61.3]); em_none = np.array([40.2, 41.7, 30.0])
    from_ctx = have * em_have / 100; from_par = (100 - have) * em_none / 100
    ax.bar(modes, from_ctx, color=C["graph"], label="correct with the answer in context")
    ax.bar(modes, from_par, bottom=from_ctx, color=C["flat"], label="correct from parametric memory")
    for i, (a, b_) in enumerate(zip(from_ctx, from_par)):
        ax.text(i, a / 2, f"{a:.1f}", ha="center", color="white", fontsize=8)
        ax.text(i, a + b_ / 2, f"{b_:.1f}", ha="center", color="black", fontsize=8)
        ax.text(i, a + b_ + 1.2, f"EM {a+b_:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set(ylabel="exact match (%)", ylim=(0, 58),
           title="Simpson's paradox: better evidence, unchanged total\n(MuSiQue n=150)")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.savefig(OUT / "fig4_decomposition.png"); plt.close(fig)


for fn in (fig_graphical_abstract, fig_budget_sweep, fig_weight_sensitivity, fig_decomposition):
    fn(); print("generated:", fn.__name__)
