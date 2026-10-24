import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/"figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":.3,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":200,"savefig.bbox":"tight"})
C={"new":"#1a73e8","old":"#9aa0a6","acc":"#188038","bad":"#d93025","warn":"#e8710a"}
v,pv,pu = 0.533, 0.613, 0.300

def fig_scaling():
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.2))
    m=np.arange(1,11)
    em=(1-(1-v)**m)*pv + ((1-v)**m)*pu
    ax=axes[0]
    ax.plot(m,em,"o-",color=C["new"],label=r"verify-once, reuse-many")
    ax.axhline(pv,ls="--",color=C["acc"],lw=1.2); ax.text(6.2,pv+.007,r"ceiling $p_V=0.613$",fontsize=7.5,color=C["acc"])
    ax.axhline(em[0],ls=":",color=C["old"],lw=1.4); ax.text(2.0,em[0]+.006,"today (m=1): 0.467",fontsize=7.5,color=C["old"])
    ax.set(xlabel="hop reuse multiplicity $m$",ylabel="expected EM",
           title=r"$\mathbb{E}[\mathrm{EM}]=(1-(1-v)^m)p_V+(1-v)^m p_U$")
    ax.legend(fontsize=7.5,loc="center right")
    ax=axes[1]
    obs=[581,66,30,38,9]; lbl=["1","2","3","4","5"]
    bars=ax.bar(lbl,obs,color=[C["old"]]+[C["new"]]*4)
    for b,o in zip(bars,obs): ax.text(b.get_x()+b.get_width()/2,o+8,str(o),ha="center",fontsize=7.5)
    ax.set(xlabel="times a distinct hop is required",ylabel="number of distinct hops",
           title="MuSiQue (n=500): 724 distinct hops fill 1000 slots\n27.6% of hop work is recomputation")
    fig.savefig(OUT/"f1_scaling.png"); plt.close(fig)

def fig_gap():
    fig,ax=plt.subplots(figsize=(7.6,2.9))
    ax.axis("off")
    rows=[("RAGCache (2024)","KV tensors","document","exact prefix","token-level"),
          ("Mnemosyne (AAAI)","retrieved docs","entity","Levenshtein thr.","retrieval only"),
          ("Semantic cache","final answers","whole query","embedding sim.","surface-level"),
          ("ToG / KG-CoT / StepChain","nothing","---","---","none"),
          ("TRACE-CAG today","final answers","whole query + state","PCC + SCAR","exact only"),
          ("This work","verified sub-answers","HOP","PCC + SCAR at hop","yes")]
    cols=["System","What is cached","Granularity","Validity guarantee","Cross-question reuse"]
    t=ax.table(cellText=rows,colLabels=cols,loc="center",cellLoc="left")
    t.auto_set_font_size(False); t.set_fontsize(7.4); t.scale(1,1.45)
    for j in range(len(cols)):
        t[0,j].set_facecolor("#e8eaed"); t[0,j].set_text_props(weight="bold")
        t[len(rows),j].set_facecolor("#e6f4ea"); t[len(rows),j].set_text_props(weight="bold")
    ax.set_title("The gap: nobody caches a verified reasoning step with a validity certificate",
                 fontsize=9.5,pad=12)
    fig.savefig(OUT/"f2_gap.png"); plt.close(fig)

def fig_evidence():
    fig,axes=plt.subplots(1,3,figsize=(10.2,2.9))
    ax=axes[0]
    ax.bar(["verified\n(n=80)","unverified\n(n=70)"],[pv,pu],color=[C["new"],C["old"]])
    ax.text(0,pv+.02,f"{pv:.3f}",ha="center",fontsize=9,fontweight="bold")
    ax.text(1,pu+.02,f"{pu:.3f}",ha="center",fontsize=9,fontweight="bold")
    ax.set(ylabel="exact match",ylim=(0,.78),title="1. A verified derivation is\n   worth 2x an unverified one")
    ax=axes[1]
    ax.pie([10,15,8],labels=["all correct\n(10)","all wrong\n(15)","INCONSISTENT\n(8)"],
           colors=[C["acc"],C["old"],C["bad"]],autopct="%1.0f%%",textprops={"fontsize":7.5},
           explode=(0,0,0.12))
    ax.set_title("2. 24.2% of shared-hop groups\n   answer the same fact differently")
    ax=axes[2]
    ax.bar(["total hop\nslots","distinct\nhops"],[1000,724],color=[C["old"],C["new"]])
    ax.annotate("",xy=(1,724),xytext=(1,1000),arrowprops=dict(arrowstyle="<->",color=C["bad"],lw=1.5))
    ax.text(1.08,860,"276 recomputations\n= 27.6% of hop work",fontsize=7.5,color=C["bad"],va="center")
    ax.set(ylabel="count",ylim=(0,1180),title="3. The redundancy the current\n   query-level cache cannot see")
    fig.savefig(OUT/"f3_evidence.png"); plt.close(fig)

for f in (fig_scaling,fig_gap,fig_evidence): f(); print("ok:",f.__name__)
