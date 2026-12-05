"""Generate every figure, table and number used in the report from runs/.

Run from the repository root after the experiments have finished:

    .venv/bin/python report/scripts/make_figures.py

Outputs:
    report/figures/*.pdf          vector figures included by main.tex
    report/generated/numbers.tex  \\newcommand macros with the headline numbers
    report/generated/results_table.tex
    report/generated/perclass_table.tex  (unused by default; handy for the appendix)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cifar_bench.data import get_spec, load_datasets  # noqa: E402
from cifar_bench.models import build_model  # noqa: E402
from cifar_bench.utils import get_device  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FIG = ROOT / "report" / "figures"
GEN = ROOT / "report" / "generated"

MODELS = ["fcn", "resnet34", "densenet121"]
DATASETS = ["cifar10", "cifar100"]
NAME = {"fcn": "Fully Connected", "resnet34": "ResNet34", "densenet121": "DenseNet121"}
DNAME = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
# Fixed categorical slots (validated all-pairs for 3 series); colour follows the model everywhere.
COLOR = {"fcn": "#257de0", "resnet34": "#f47230", "densenet121": "#00b894"}
LINESTYLE = {"fcn": (0, (1, 1.5)), "resnet34": (0, (5, 2)), "densenet121": "solid"}
MARKER = {"fcn": "o", "resnet34": "s", "densenet121": "^"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

COL_W = 3.33   # ACM sigconf column width (in)
FULL_W = 7.0   # full text width (in)


def load(dataset: str, model: str) -> tuple[dict, dict]:
    d = RUNS / dataset / model
    return json.loads((d / "history.json").read_text()), json.loads((d / "metrics.json").read_text())


def check_complete() -> None:
    for ds in DATASETS:
        for m in MODELS:
            h, met = load(ds, m)
            if met["epochs_run"] < 50 or len(h["train_loss"]) < 50:
                raise SystemExit(f"{ds}/{m} has only {met['epochs_run']} epochs; finish the runs first.")


def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points",
                va="center", ha="left", fontsize=6.5, color=TEXT)
    ax.plot([x], [y], marker="o", ms=3, color=color, zorder=5)


# ---------------------------------------------------------------- figures
def fig_val_accuracy() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.45))
    ylim = {"cifar10": 100, "cifar100": 70}
    offsets = {"fcn": 0, "resnet34": -5, "densenet121": 5}
    for ax, ds in zip(axes, DATASETS):
        for m in MODELS:
            h, _ = load(ds, m)
            ep = np.arange(1, len(h["val_acc"]) + 1)
            ax.plot(ep, h["val_acc"], color=COLOR[m], ls=LINESTYLE[m], label=NAME[m])
            end_label(ax, ep[-1], h["val_acc"][-1], f"{NAME[m]} {h['val_acc'][-1]:.1f}%",
                      COLOR[m], offsets[m])
            # LR reductions (ReduceLROnPlateau) shown as small triangles on the curve
            for i in range(1, len(h["lr"])):
                if h["lr"][i] < h["lr"][i - 1]:
                    ax.plot([ep[i]], [h["val_acc"][i]], marker="v", ms=4.5, color=COLOR[m],
                            mec="white", mew=0.6, zorder=6)
        ax.set(title=f"{DNAME[ds]}: validation accuracy", xlabel="Epoch", ylabel="Accuracy (%)",
               xlim=(0, 50), ylim=(0, ylim[ds]))
        ax.set_xticks([0, 10, 20, 30, 40, 50])
    handles = [plt.Line2D([], [], color=COLOR[m], ls=LINESTYLE[m], label=NAME[m]) for m in MODELS]
    handles.append(plt.Line2D([], [], marker="v", ls="none", color=TEXT2, label="Learning rate reduced"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=7, rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "val_accuracy.pdf")
    plt.close(fig)


def fig_loss_gap() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.6), sharex=True)
    for r, ds in enumerate(DATASETS):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            h, _ = load(ds, m)
            ep = np.arange(1, len(h["train_loss"]) + 1)
            ax.plot(ep, h["train_loss"], color=COLOR[m], ls="solid", label="Train")
            ax.plot(ep, h["val_loss"], color=COLOR[m], ls=(0, (4, 2)), alpha=0.9, label="Validation")
            ax.set_title(f"{NAME[m]} / {DNAME[ds]}")
            if r == 1:
                ax.set_xlabel("Epoch")
            if c == 0:
                ax.set_ylabel("Cross-entropy loss")
            ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "loss_curves.pdf")
    plt.close(fig)


def fig_efficiency(metrics: dict) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    # (dx, dy, ha) label offsets in points, chosen so no label collides with a marker or another label
    place = {("fcn", "cifar10"): (0, 10, "center"), ("fcn", "cifar100"): (0, 10, "center"),
             ("resnet34", "cifar10"): (-7, 0, "right"), ("resnet34", "cifar100"): (-7, 0, "right"),
             ("densenet121", "cifar10"): (-7, 0, "right"), ("densenet121", "cifar100"): (-7, 0, "right")}
    for m in MODELS:
        for ds, filled in (("cifar10", True), ("cifar100", False)):
            met = metrics[ds][m]
            x, y = met["training_time_s"] / 60, met["test_acc"]
            ax.plot([x], [y], marker=MARKER[m], ms=7, ls="none",
                    mfc=COLOR[m] if filled else "white", mec=COLOR[m], mew=1.5, zorder=5)
            dx, dy, ha = place[(m, ds)]
            ax.annotate(NAME[m], (x, y), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6, color=TEXT, va="center", ha=ha)
    ax.plot([], [], marker="o", ls="none", mfc=TEXT2, mec=TEXT2, label="CIFAR-10 (filled)")
    ax.plot([], [], marker="o", ls="none", mfc="white", mec=TEXT2, label="CIFAR-100 (hollow)")
    ax.legend(frameon=False, loc="lower right")
    ax.set(xlabel="Total training time, 50 epochs (min)", ylabel="Test accuracy (%)",
           xlim=(0, 19), ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(FIG / "efficiency.pdf")
    plt.close(fig)


def fig_samples() -> None:
    spec = get_spec("cifar10")
    ds = spec.cls(root=str(ROOT / "data" / "cifar10"), train=True, download=False)
    targets = np.asarray(ds.targets)
    fig, axes = plt.subplots(2, 10, figsize=(COL_W, 0.95))
    for c in range(10):
        idx = np.flatnonzero(targets == c)[:2]
        for r in range(2):
            ax = axes[r, c]
            ax.imshow(ds.data[idx[r]])
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(spec.classes[c], fontsize=5.5, pad=1.5)
    fig.subplots_adjust(wspace=0.06, hspace=0.06, left=0, right=1, top=0.86, bottom=0)
    fig.savefig(FIG / "cifar10_samples.pdf", dpi=300)
    plt.close(fig)


@torch.no_grad()
def predictions(ds_name: str, model_name: str, device) -> tuple[np.ndarray, np.ndarray]:
    spec = get_spec(ds_name)
    _, _, test = load_datasets(ds_name, str(ROOT / "data"), 0.5, True, 42)
    loader = DataLoader(test, batch_size=500, shuffle=False, num_workers=0)
    model = build_model(model_name, spec.num_classes, 0.3, False).to(device)
    state = torch.load(RUNS / ds_name / model_name / "best.pt", map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def fig_confusion(preds: dict) -> dict:
    """Per-class accuracy heatmap (models x classes) and DenseNet121 confusion matrix (CIFAR-10)."""
    classes = get_spec("cifar10").classes
    perclass = {}
    for m in MODELS:
        y, p = preds[m]
        perclass[m] = np.array([(p[y == c] == c).mean() * 100 for c in range(10)])

    # Per-class accuracy heatmap
    fig, ax = plt.subplots(figsize=(COL_W, 1.25))
    mat = np.stack([perclass[m] for m in MODELS])
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if mat[i, j] > 60 else TEXT)
    ax.set_yticks(range(3), [NAME[m] for m in MODELS])
    ax.set_xticks(range(10), classes, rotation=45, ha="right")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(FIG / "perclass_cifar10.pdf")
    plt.close(fig)

    # Confusion matrix for the best model
    y, p = preds["densenet121"]
    cm = np.zeros((10, 10))
    for t, q in zip(y, p):
        cm[t, q] += 1
    cm = cm / cm.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if cm[i, j] >= 1:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cm[i, j] > 60 else TEXT)
    ax.set_xticks(range(10), classes, rotation=45, ha="right")
    ax.set_yticks(range(10), classes)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_densenet_cifar10.pdf")
    plt.close(fig)

    top = []
    for i in range(10):
        for j in range(10):
            if i != j:
                top.append((cm[i, j], classes[i], classes[j]))
    top.sort(reverse=True)
    return {"perclass": perclass, "top_confusions": top[:5]}


# ---------------------------------------------------------------- tables / numbers
def macro_name(*parts: str) -> str:
    rename = {"cifar10": "Ten", "cifar100": "Hundred", "fcn": "Fcn", "resnet34": "Res",
              "densenet121": "Dense"}
    return "\\" + "".join(rename.get(p, p) for p in parts)


def write_generated(metrics: dict, histories: dict, conf: dict, recomputed: dict) -> None:
    lines = ["% Auto-generated by report/scripts/make_figures.py -- do not edit by hand."]
    for ds in DATASETS:
        for m in MODELS:
            met, h = metrics[ds][m], histories[ds][m]
            gap = h["train_acc"][-1] - h["val_acc"][-1]
            vals = {
                "TestAcc": f"{met['test_acc']:.2f}",
                "TestLoss": f"{met['test_loss']:.3f}",
                "ValAcc": f"{met['best_val_acc']:.2f}",
                "BestEpoch": f"{met['best_epoch']}",
                "TrainAcc": f"{h['train_acc'][-1]:.2f}",
                "Gap": f"{gap:.2f}",
                "Time": f"{met['training_time_s']:.0f}",
                "TimeMin": f"{met['training_time_s'] / 60:.1f}",
                "EpochTime": f"{np.mean(h['epoch_time']):.1f}",
                "Params": f"{met['parameters'] / 1e6:.2f}",
            }
            for k, v in vals.items():
                lines.append(f"\\newcommand{{{macro_name(ds, m, k)}}}{{{v}}}")
    for m in MODELS:
        lines.append(f"\\newcommand{{{macro_name('cifar10', m, 'Recomputed')}}}{{{recomputed[m]:.2f}}}")
    for k, (pct, a, b) in enumerate(conf["top_confusions"][:3], 1):
        lines.append(f"\\newcommand{{\\TopConf{'ABC'[k - 1]}}}{{{a}$\\rightarrow${b} ({pct:.1f}\\%)}}")
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")

    rows = []
    for ds in DATASETS:
        best = max(MODELS, key=lambda m: metrics[ds][m]["test_acc"])
        for i, m in enumerate(MODELS):
            met, h = metrics[ds][m], histories[ds][m]
            acc = f"{met['test_acc']:.2f}"
            acc = f"\\textbf{{{acc}}}" if m == best else acc
            first = f"\\multirow{{3}}{{*}}{{{DNAME[ds]}}}" if i == 0 else ""
            rows.append(
                f"{first} & {NAME[m]} & {met['parameters'] / 1e6:.2f} & {h['train_acc'][-1]:.2f} & "
                f"{met['best_val_acc']:.2f} & {acc} & {met['test_loss']:.3f} & "
                f"{np.mean(h['epoch_time']):.1f} & {met['training_time_s'] / 60:.1f} \\\\")
        rows.append("\\midrule" if ds == "cifar10" else "")
    (GEN / "results_table.tex").write_text("\n".join(r for r in rows if r) + "\n")

    classes = get_spec("cifar10").classes
    pc = conf["perclass"]
    prow = [" & ".join(["Class"] + [NAME[m] for m in MODELS]) + " \\\\ \\midrule"]
    for c, name in enumerate(classes):
        prow.append(" & ".join([name] + [f"{pc[m][c]:.1f}" for m in MODELS]) + " \\\\")
    (GEN / "perclass_table.tex").write_text("\n".join(prow) + "\n")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    check_complete()
    metrics = {ds: {m: load(ds, m)[1] for m in MODELS} for ds in DATASETS}
    histories = {ds: {m: load(ds, m)[0] for m in MODELS} for ds in DATASETS}

    fig_val_accuracy()
    fig_loss_gap()
    fig_efficiency(metrics)
    fig_samples()

    device = get_device("auto")
    preds = {m: predictions("cifar10", m, device) for m in MODELS}
    recomputed = {m: (p == y).mean() * 100 for m, (y, p) in preds.items()}
    for m in MODELS:
        print(f"{m}: recomputed test acc {recomputed[m]:.2f} vs logged {metrics['cifar10'][m]['test_acc']:.2f}")
    conf = fig_confusion(preds)
    print("Top confusions (DenseNet121, CIFAR-10):", conf["top_confusions"])
    write_generated(metrics, histories, conf, recomputed)
    print(f"Wrote figures to {FIG} and tables/macros to {GEN}")


if __name__ == "__main__":
    main()
