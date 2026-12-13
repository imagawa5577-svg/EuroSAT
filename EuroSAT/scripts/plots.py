from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from data import CLASSES, load_eurosat, make_split

RESULTS = Path("results")
FIGURES = Path("figures")

# one fixed colour per method, the same in every figure
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
TEXT, GREY, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12,
    "text.color": TEXT, "axes.labelcolor": GREY, "axes.edgecolor": GRID,
    "xtick.color": GREY, "ytick.color": GREY,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": GRID,
})


def accuracy(name):
    d = np.load(RESULTS / f"{name}.npz")
    return 100 * (d["y_true"] == d["y_pred"]).mean()


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", FIGURES / name)


# "HerbaceousVegetation" -> "Herbaceous\nVegetation"
def two_lines(name):
    return "".join("\n" + c if c.isupper() and i > 0 else c for i, c in enumerate(name))


# figure 1: random training images, one column per class
def plot_samples(X, y, train, rows=3):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(rows, 10, figsize=(14, 4.3))
    for c in range(10):
        picks = rng.choice(train[y[train] == c], rows, replace=False)
        for r in range(rows):
            axes[r, c].imshow(X[picks[r]])
            axes[r, c].axis("off")
        axes[0, c].set_title(two_lines(CLASSES[c]), fontsize=11, fontweight="normal", loc="center")
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    save(fig, "1_samples.png")


# figure 2: test accuracy of the five models
def plot_accuracy():
    names = ["bovw_k10", "bovw_k100", "bovw_k500", "cnn", "resnet50"]
    labels = ["BoVW + SVM, k=10", "BoVW + SVM, k=100", "BoVW + SVM, k=500",
              "Two-layer CNN", "Fine-tuned ResNet-50"]
    values = [accuracy(n) for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.barh(labels, values, height=0.5, color=[BLUE, BLUE, BLUE, ORANGE, GREEN])
    for i, v in enumerate(values):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xlabel("test accuracy (%)")
    ax.set_title("Test accuracy on the same 5,400 images")
    save(fig, "2_accuracy.png")


# shared look of the two line charts
def style_lines(ax, ylabel, ticks):
    ax.set_ylim(ticks[0], ticks[-1] + 2)
    ax.set_yticks(ticks)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.tick_params(length=0)


# figure 3: effect of the vocabulary size on the traditional method
def plot_vocabulary():
    ks = [10, 100, 500]
    values = [accuracy(f"bovw_k{k}") for k in ks]
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(range(3), values, color=BLUE, linewidth=2.5, marker="o", markersize=9)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.1f}%", (i, v), (0, -24), textcoords="offset points",
                    ha="center", fontweight="bold")
    ax.set_xticks(range(3), ks)
    ax.set_xlim(-0.3, 2.3)
    ax.set_xlabel("number of visual words (k)")
    ax.set_title("BoVW + SVM: more visual words help")
    style_lines(ax, "test accuracy (%)", [50, 60, 70, 80])
    save(fig, "3_vocabulary.png")


# figure 4: validation accuracy after every training epoch
def plot_training():
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for name, label, color, offset, side in [
            ("resnet50", "Fine-tuned ResNet-50", GREEN, (12, -5), "left"),
            ("cnn", "Two-layer CNN", ORANGE, (4, -24), "right")]:
        acc = 100 * np.load(RESULTS / f"{name}.npz")["val_acc"]
        ax.plot(range(1, len(acc) + 1), acc, color=color, linewidth=2.5)
        ax.plot(len(acc), acc[-1], color=color, marker="o", markersize=9)
        ax.annotate(f"{label}  {acc[-1]:.1f}%", (len(acc), acc[-1]), offset,
                    textcoords="offset points", ha=side, fontweight="bold")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlim(0, 31)
    ax.set_xlabel("epoch")
    ax.set_title("Pretrained ResNet-50 starts higher and stays higher")
    style_lines(ax, "validation accuracy (%)", [70, 80, 90, 100])
    save(fig, "4_training.png")


# figure 5: confusion matrix of the best model
def plot_confusion():
    d = np.load(RESULTS / "resnet50.npz")
    cm = confusion_matrix(d["y_true"], d["y_pred"])
    errors = cm.copy()
    np.fill_diagonal(errors, 0)                   # colour shows the errors only
    fig, ax = plt.subplots(figsize=(8.5, 7.4))
    ax.imshow(errors, cmap="Blues", vmin=0, vmax=errors.max() * 1.25)
    for i in range(10):
        for j in range(10):
            if i == j:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#efefef", linewidth=0))
                ax.text(j, i, cm[i, j], ha="center", va="center", color=GREY)
            elif cm[i, j] > 0:
                dark = cm[i, j] > 0.6 * errors.max()
                ax.text(j, i, cm[i, j], ha="center", va="center", fontweight="bold",
                        color="white" if dark else TEXT)
    ax.set_xticks(range(10), CLASSES, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xticks(np.arange(-0.5, 10), minor=True)
    ax.set_yticks(np.arange(-0.5, 10), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, labelcolor=TEXT)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(f"Fine-tuned ResNet-50: {errors.sum()} errors in {cm.sum():,} test images\n"
                 "(grey = correct, blue = errors)")
    save(fig, "5_confusion.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    X, y = load_eurosat()
    train, val, test = make_split(y)
    plot_samples(X, y, train)
    plot_accuracy()
    plot_vocabulary()
    plot_training()
    plot_confusion()
