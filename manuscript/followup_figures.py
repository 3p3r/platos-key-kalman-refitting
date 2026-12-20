"""Vector plots from the two portable, audited exports."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

THIS=Path(__file__).resolve().parent
DATA=THIS.parent/"reports"/"evidence"
ink="#182c35"
teal="#006f6a"
rust="#a43e14"
muted="#506474"
mpl.rcParams.update({"pdf.fonttype":42,"font.size":8,"text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":muted,"ytick.color":muted,"axes.edgecolor":"#b6c6c8"})


def write(f,k):
    f.savefig(THIS/(k+"-plot.pdf"),metadata={"CreationDate":None,"Creator":"Matplotlib"})
    plt.close(f)


def signal():
    d=json.loads((DATA/"four-views.json").read_text())
    c=np.array(d["methods"]["covariance"])
    r=c/np.sqrt(np.outer(c.diagonal(),c.diagonal()))
    fig=plt.figure(figsize=(6.28,2.18))
    mat=fig.add_axes([.035,.149,.28,.72])
    mat.set(xlim=(0,4),ylim=(4,0),xticks=np.arange(4)+.5,yticks=np.arange(4)+.5)
    mat.set_xticklabels(["1","2","3","4"])
    mat.set_yticklabels(["1","2","3","4"])
    mat.tick_params(length=0,pad=2)
    mat.spines[:].set_visible(False)
    for i,row in enumerate(r):
        for j,v in enumerate(row):
            color="#145957" if i==j else "#deefec"
            mat.add_patch(Rectangle((j,i),1,1,fc=color,ec="white",lw=1.2))
            mat.text(j+.5,i+.5,f"{v:.3f}",ha="center",va="center",fontsize=7.7,
                     color="white" if i==j else ink)
    mat.set_title("Errors by wording",loc="left",fontsize=9.1,fontweight="bold",pad=5)
    ax=fig.add_axes([.455,.149,.523,.72])
    ax.set(xlim=(0,.16),ylim=(-.38,3.64),yticks=[],xticks=[0,.04,.08,.12,.16])
    ax.spines[["left","right","top"]].set_visible(False)
    ax.grid(axis="x",color="#dfe5e7",lw=.5,zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2,pad=2,labelsize=7.4)
    ax.set_title("Mean squared error",loc="left",fontsize=9.1,fontweight="bold",pad=5)
    for y,k,name in [(2.25,"kalman","Diagonal Kalman"),(.32,"gls","Full covariance")]:
        ax.text(0,y+.82,name,fontweight="bold",fontsize=8,va="center")
        for level,v,title,col in [(y+.24,d["methods"]["methods"][k]["predicted"],"Forecast",rust),
                                  (y-.24,d["scores"]["mse"][k],"Observed",teal)]:
            ax.barh(level,v,height=.35,color=col)
            ax.text(-.004,level,title,ha="right",va="center",fontsize=7.6)
            ax.text(v+.002,level,f"{v:.3f}",ha="left",va="center",fontsize=7.4)
    write(fig,"signal")


def book():
    d=json.loads((DATA/"chapter.json").read_text())
    f=plt.figure(figsize=(6.28,1.65))
    ax=f.add_axes([0,0,1,1])
    ax.axis("off")
    headers=["Question","Unedited","Initial","Corrected","Withdrawn"]
    start=[.008,.22,.46,.642,.828]
    for x,h in zip(start,headers):
        ax.text(x,.898,h,fontweight="bold",va="center",fontsize=8.6)
    ax.axhline(.79,color=ink,lw=.7)
    for j,(idx,v) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        y=.685-.19*j
        if idx==1:
            ax.add_patch(Rectangle((.811,y-.085),.187,.17,fc="#f9e9dd",ec="none"))
        if j==2:
            ax.axhline(.4,color="#c9d2d4",lw=.5)
        ax.text(start[0],y,f"{list(d['initial'])[idx]} · {v+4}",va="center",fontweight="bold")
        for i,k in enumerate(("native","base","corrected","final")):
            s=d["records"][f"fact-{idx}"][k][v]["line"].strip()
            if len(s)>16:
                s=s[:13].rstrip()+"…"
            col=muted if k=="native" else (rust if idx==1 and k=="final" else
                 teal if idx==0 and k in ("corrected","final") else ink)
            ax.text(start[i+1],y,s,va="center",color=col,fontsize=8.1,
                    fontweight="bold" if col in (teal,rust) else "normal")
    ax.axhline(.015,color=ink,lw=.7)
    write(f,"book")


if __name__=="__main__":
    signal()
    book()
