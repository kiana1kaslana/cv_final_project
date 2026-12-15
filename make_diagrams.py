"""Export editable vector diagrams and PNGs for the report and presentation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, text, width=3.2, height=0.85, color="#e7eff9", fontsize=11):
    ax.add_patch(FancyBboxPatch((x-width/2, y-height/2), width, height,
                 boxstyle="round,pad=0.06,rounding_size=0.09", fc=color, ec="#345679", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color="#172f48")


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#345679"})


def main():
    plt.rcParams['pdf.fonttype']=42
    out = Path("docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 10.4))
    ax.axis("off")
    ax.text(5, 10, "Ground-cover segmentation: experiment workflow", ha="center", weight="bold", fontsize=16)
    texts = ["Pinned HF data + SHA256 checks", "Audit class IDs and paired images\nReject exact RGB duplicates across splits",
             "Official train split\nAugmentation; no test data", "Randomly initialized U-Net\nNo pretrained weights",
             "2 x 2 ablation study\nContext / boundary supervision", "Select on fixed validation split\nmIoU, Dice, per-class results",
             "Freeze selected model\nTest-image inference only", "Verify official submission schema\nCode + checkpoints + logs + paper"]
    for i, text in enumerate(texts):
        y = 9-i*1.12
        box(ax, 5, y, text, width=6.8, color="#e6f3ee" if i in (3, 6) else "#e7eff9")
        if i:
            arrow(ax, (5, y+1.12-0.43), (5, y+0.44))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"workflow.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4.2), layout="constrained")
    ax.set(xlim=(0, 13), ylim=(0, 5))
    ax.axis("off")
    ax.text(6.5, 4.65, "Scratch U-Net with optional context and boundary supervision", ha="center", fontsize=17, weight="bold")
    for x, label in [(1.2, "RGB\nimage"), (4.1, "U-Net\nencoder"), (7, "Multi-scale\ncontext"), (9.9, "U-Net\ndecoder")]:
        box(ax, x, 3, label, width=2.2, height=1.0, color="#e6f3ee" if x==7 else "#e7eff9", fontsize=16)
    for x in (2.3, 5.2, 8.1):
        arrow(ax, (x, 3), (x+0.7, 3))
    ax.annotate("Skip features", xy=(9.9, 3.55), xytext=(4.1, 4.0), ha="center",
                arrowprops={"arrowstyle": "->", "connectionstyle": "angle,angleA=0,angleB=90", "color": "#345679"}, fontsize=15)
    box(ax, 7, 1.1, "4-class segmentation\nCE + soft Dice", width=3.2, fontsize=16)
    box(ax, 11, 1.1, "Auxiliary boundary\nBalanced BCE", width=3.2, color="#fff0dc", fontsize=16)
    arrow(ax, (9.4, 2.48), (7, 1.55))
    arrow(ax, (10.3, 2.48), (11, 1.55))
    ax.text(2.6, 1.1, "Random initialization; no pretrained weights.\nBoundary targets use training masks only.", fontsize=13, ha="center", va="center")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"architecture.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
