import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
names=["BA-HAM","Budgeted\nRetrieval","HiAgent","APC"]
mean=[64261,67622,100971,425220]
lo=[63157,66174,98363,403777]; hi=[65650,69360,103963,448928]
cols=["#000000","#777777","#444444","#a0a0a0"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
fig,ax=plt.subplots(figsize=(5.33,3.8),dpi=300)
err=[[m-l for m,l in zip(mean,lo)],[h-m for m,h in zip(mean,hi)]]
ax.bar(range(4),mean,width=0.6,color=cols,yerr=err,ecolor="black",capsize=4,error_kw={"elinewidth":1})
for i,(m,h) in enumerate(zip(mean,hi)):
    ax.text(i,h+8000,f"{m:,}",ha="center",va="bottom",fontsize=10)
ax.set_xticks(range(4)); ax.set_xticklabels(names)
ax.set_ylabel("Mean tokens per episode")
ax.set_ylim(0,500000)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v):,}"))
ax.yaxis.grid(True,color="#cccccc",linewidth=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("token_usage.png",dpi=300)
