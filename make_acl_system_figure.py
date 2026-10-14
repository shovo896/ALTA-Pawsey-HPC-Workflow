import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(15, 7.2))
ax.set_xlim(0, 15); ax.set_ylim(0, 8); ax.axis("off")

def box(x, y, w, h, title, lines, color):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.12",
                       linewidth=1.8, edgecolor=color, facecolor=color + "18")
    ax.add_patch(p)
    ax.text(x+w/2, y+h-0.28, title, ha="center", va="top", weight="bold", fontsize=11, color=color)
    ax.text(x+w/2, y+h/2-0.12, lines, ha="center", va="center", fontsize=9.2, linespacing=1.35)
    return (x, y, w, h)

def arrow(a, b, label=""):
    x1,y1,w1,h1=a; x2,y2,w2,h2=b
    ar=FancyArrowPatch((x1+w1,y1+h1/2),(x2,y2+h2/2),arrowstyle="-|>",mutation_scale=15,
                       linewidth=1.6,color="#334155",connectionstyle="arc3,rad=0")
    ax.add_patch(ar)
    if label: ax.text((x1+w1+x2)/2, y1+h1/2+0.18, label, ha="center", fontsize=8.5, color="#334155")

inp=box(.3,5.0,2.25,1.65,"INPUT","Text $x$\nVariety $v$ (AU/UK)\nSource $s$ (Google/Reddit)","#0F766E")
enc=box(3.0,5.0,2.55,1.65,"SHARED ENCODER","DeBERTa-v3-large\n5-fold $\times$ 3 seeds\nmean probability + disagreement","#1D4ED8")
sent=box(6.1,6.0,2.35,1.35,"SENTIMENT HEAD","task-specific MLP\n$p_{sent}$","#7C3AED")
sarc=box(6.1,4.15,2.35,1.55,"SARCASM HEAD","text + metadata residual\nsentiment-conditioned gate\n$p_{sarc}$","#BE123C")
unc=box(9.05,4.75,2.35,1.75,"UNCERTAINTY ROUTER","threshold proximity\nensemble disagreement\nvalidation-only gate","#B45309")
spec=box(9.05,1.95,2.35,1.75,"SPECIALISTS","Qwen3 embedding\nneural fusion\nretrieval + reranking","#0369A1")
cal=box(12.0,4.75,2.55,1.75,"CALIBRATION","task/variety thresholds\nAU: .552 / .531\nUK: .500 / .559","#047857")
out=box(12.0,1.95,2.55,1.75,"FINAL OUTPUT","sentiment $\in\{0,1\}$\nsarcasm $\in\{0,1\}$\nconfidence + audit trail","#4338CA")

arrow(inp,enc,"tokenize")
arrow(enc,sent); arrow(enc,sarc)
arrow(sarc,unc); arrow(sent,unc)
arrow(unc,cal,"confident")
ax.add_patch(FancyArrowPatch((10.23,4.75),(10.23,3.70),arrowstyle="-|>",mutation_scale=15,linewidth=1.6,color="#334155"))
ax.text(10.45,4.18,"uncertain only",fontsize=8.5,color="#334155")
arrow(spec,out,"accepted correction")
ax.add_patch(FancyArrowPatch((13.27,4.75),(13.27,3.70),arrowstyle="-|>",mutation_scale=15,linewidth=1.6,color="#334155"))

ax.text(7.5,7.75,"Variety-Aware Multi-Task System",ha="center",va="top",fontsize=16,weight="bold",color="#0F172A")
ax.text(7.5,.55,"All model selection, routing, and thresholds use out-of-fold/development predictions only; hidden test labels are never accessed.",ha="center",fontsize=9.5,color="#475569")
plt.tight_layout()
plt.savefig(r"C:\Users\Shuvo\Downloads\ACL_PAPER_ANALYSIS_ALL (1)\fig00_system_architecture.png", dpi=320, bbox_inches="tight", facecolor="white")
plt.savefig(r"C:\Users\Shuvo\Downloads\ACL_PAPER_ANALYSIS_ALL (1)\fig00_system_architecture.pdf", bbox_inches="tight", facecolor="white")
