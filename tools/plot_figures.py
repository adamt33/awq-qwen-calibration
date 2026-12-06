"""Re-create the two data figures on a CPU: python tools/plot_figures.py."""
import json
import statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

repo = Path(__file__).resolve().parents[1]
out = repo / "figures"
out.mkdir(exist_ok=True)
def load(name):
    return json.loads((repo/"results"/(name+".json")).read_text())

single = load("calibration_domains")["runs"]
mixed = load("mixed_calibration")["runs"]
fig, axes = plt.subplots(1,2,figsize=(7.6,3.05),layout="constrained")
for ax,dom,title in zip(axes,("wikitext","biomedical"),("WikiText evaluation","Biomedical evaluation")):
    key = dom+"_perplexity"
    groups = ([r[key] for r in single if r["calibration_domain"]=="wikitext"],
              [r[key] for r in mixed], [r[key] for r in single if r["calibration_domain"]=="biomedical"])
    for j, group in enumerate(groups):
        ax.scatter([j-.035,j,j+.035],group,facecolors="white",edgecolors="#525b61",s=22,
                   label="One draw" if j == 0 else None)
    ax.plot([0,1,2],list(map(st.mean,groups)),color="#166282",marker="D",ms=4,lw=1.2,label="Mean")
    ax.set(xticks=[0,1,2],xticklabels=["0%","50%","100%"],xlabel="Biomedical share of calibration",
           ylabel="Perplexity",title=title,xlim=(-.14,2.14))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.15)
axes[0].legend(loc="best",frameon=False,fontsize=8)
fig.savefig(out/"figure2_calibration.png",dpi=220);plt.close(fig)

p = load("piqa_search_budget_console")
m = p["metrics"]["acc_norm"]
fig,ax = plt.subplots(figsize=(7.25,3.05),layout="constrained")
ax.axvline(0,ls="--",lw=1,color="#72797e")
for pos,seed in enumerate(("42","123","456")):
    val = 100*m["by_seed"][seed]["net_correct"]/p["n_questions"]
    ax.plot(val,4-pos,"o",color="#166282",ms=5)
    ax.annotate(f"{val:+.3f}",(val,4-pos),xytext=(6,0),textcoords="offset points",va="center",fontsize=8)
for y,metric in ((1,"acc_norm"),(0,"acc")):
    data=p["metrics"][metric]; mean=data["mean_difference_pp"];lo,hi=data["paired_question_95pct_interval_pp"]
    ax.errorbar([mean],[y],xerr=[[mean-lo],[hi-mean]],fmt="D",color="#a35622",capsize=3,ms=5,lw=1.3)
ax.set(yticks=[0,1,2,3,4],yticklabels=["Raw mean","Length-normalized mean","Seed 456","Seed 123","Seed 42"],
       xlabel="Accuracy difference: fixed 8 minus full 20 (percentage points)",ylim=(-.45,4.5),
       title="PIQA on Qwen2.5-1.5B",xlim=(-1.14,1.14))
ax.spines[["top","right"]].set_visible(False)
fig.savefig(out/"figure3_piqa.png",dpi=220);plt.close(fig)
print("Wrote Figure 2 and Figure 3 to",out)
