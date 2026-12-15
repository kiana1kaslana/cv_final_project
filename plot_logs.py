import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(run):
    run = Path(run)
    with (run / "metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    x = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.7), layout="constrained")
    for ax, title, keys in zip(axes, ["Loss", "Mean IoU", "Pixel accuracy", "Validation macro Dice"],
                               [("train_loss", "val_loss"), ("train_miou", "val_miou"),
                                ("train_accuracy", "val_accuracy"), ("val_macro_dice",)]):
        for key in keys:
            ax.plot(x, [float(r[key]) for r in rows], marker="o", label=key)
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(run / "training_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    plot(p.parse_args().run)
