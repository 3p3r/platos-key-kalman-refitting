"""Render paired prompt scores as a vector graphic. No weights or GPU required."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from audit import check, DATA

rows = check(json.loads(DATA.read_text()))
rows = sorted(enumerate(rows),key=lambda p: -p[1][2]["address"]["boosts"][p[0]])
ink, muted, teal, rust = "#182c35", "#54616d", "#006f6a", "#a43e14"
plt.rcParams.update({"font.size":8.4, "text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":muted,"pdf.fonttype":42,"axes.linewidth":.5})
fig=plt.figure(figsize=(6.28,2.51))
fields=[("scores",.5,"Subject score",(.25,.25),(-.05,1.05),[0,.5,1]),
        ("boosts",6,"First-token boost",(.561,.254),(-6,17),[-5,0,6,10,15])]
for j,(field,t,title,(x,width),lim,ticks) in enumerate(fields):
    ax=fig.add_axes([x,.13,width,.71])
    ax.set(ylim=(9.5,-.5),xlim=lim,xticks=ticks,yticks=[])
    ax.set_title(title,fontweight="bold",size=8.6,pad=4)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set_color(muted)
    ax.tick_params(axis="x",length=2,pad=2,labelsize=8)
    ax.axvline(t,color=ink,linewidth=.95,linestyle=(0,(2,2)),zorder=1)
    for y,(i,(name,before,after)) in enumerate(rows):
        active=after["address"]["rls"]
        a,b=[r["address"][field][i] for r in (before,after)]
        shade=rust if active else teal
        ax.hlines(y,a,b,color="#87929a",lw=1.1,zorder=2)
        ax.scatter(a,y,s=17,lw=.9,edgecolors=ink,facecolors="white",zorder=3)
        ax.scatter(b,y,s=19,marker="D" if active else "s",color=shade,lw=.3,zorder=4)
        if j==0:
            ax.text(-.055,y,name,transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=8.0)
        else:
            out=after["teacher"].strip() if active else "off"
            ax.text(1.084,y,out,transform=ax.get_yaxis_transform(),ha="left",va="center",
                    color=rust if active else muted,fontsize=7.8,fontweight="bold" if active else "normal")
fig.text(.237,.864,"Name added",ha="right",fontsize=8.6,fontweight="bold")
fig.text(.836,.864,"Edit output",ha="left",fontsize=8.6,fontweight="bold")
legend=[Line2D([],[],color=ink,marker="o",markerfacecolor="white",label="Original question"),
        Line2D([],[],color=teal,marker="s",label="Name added, gate off"),
        Line2D([],[],color=rust,marker="D",label="Name added, gate on")]
fig.legend(handles=legend,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.01),frameon=False,
           fontsize=8.1,handlelength=1,handletextpad=.4,columnspacing=1.9,markerscale=.8)
fig.savefig(Path(__file__).with_name("pairs.pdf"),metadata={"CreationDate":None,"Creator":"Matplotlib"})
