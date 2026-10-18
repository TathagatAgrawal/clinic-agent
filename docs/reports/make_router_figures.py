"""Regenerate the figures and statistics of the round-2 trained-router report.

Run from the repository root:
``uv run --with matplotlib python docs/reports/make_router_figures.py``.
It reads the artifacts in ``models/``, the comparison reports in ``eval/reports`` and the
sensitivity study in ``docs/reports/router_hparam_sensitivity.json``, refits the model on the
training split to draw the training and learning curves, and recomputes per-case decisions on the
held-out and development test splits for a paired bootstrap.
"""

from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from clinic_agent.config import REPO_ROOT, get_settings
from clinic_agent.db.engine import get_session_factory
from clinic_agent.evaluation.cases import load_split, primary_label
from clinic_agent.evaluation.router_eval import (
    classifier_probabilities,
    similarity_decisions,
)
from clinic_agent.matching.classifier import RouterModel
from clinic_agent.matching.embeddings import FastEmbedder, get_embedder
from clinic_agent.training.augment import KINDS, perturb
from clinic_agent.training.dataset import CLASSES
from clinic_agent.training.metrics import classifier_decisions, entries_from_config
from clinic_agent.training.train import _features, _label_indices, embed_cases

REPORTS = REPO_ROOT / "docs" / "reports"
OUT = REPORTS / "figures"
EVAL_REPORTS = REPO_ROOT / "eval" / "reports"
COLORS = {"similarity": "#c0504d", "v2": "#2a6f97", "v3": "#7a9a5a", "grey": "#8a8a8a"}
SHORT = {
    "general_medicine": "General\nMedicine",
    "pediatrics": "Pediatrics",
    "dermatology": "Dermatology",
    "ent": "ENT",
    "orthopedics": "Orthopedics",
    "out_of_scope": "Out of\nscope",
}
# Round-1 cross-validated log loss (812 cases, bge-small) for the data-scaling figure.
ROUND1_CV = {"log_loss": 0.482, "accuracy": 0.8325}


def latest(pattern: str) -> dict:
    """Load the newest report matching a glob in ``eval/reports``.

    Args:
        pattern: Glob pattern.

    Returns:
        The parsed JSON.
    """
    return json.loads(sorted(EVAL_REPORTS.glob(pattern))[-1].read_text())


def savefig(name: str) -> None:
    """Save the current figure and close it.

    Args:
        name: File name inside the figures directory.
    """
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160)
    plt.close()


def fig_dataset() -> None:
    """Stacked bars of class counts per split."""
    splits = ("train", "val", "test", "heldout")
    names = {
        "train": "train",
        "val": "val",
        "test": "dev test",
        "heldout": "held-out test",
    }
    counts = {s: {c: 0 for c in CLASSES} for s in splits}
    for split in splits:
        for case in load_split(split):
            counts[split][primary_label(case)] += 1
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    palette = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#9d9d9d"]
    left = np.zeros(len(splits))
    for color, cls in zip(palette, CLASSES, strict=True):
        vals = np.array([counts[s][cls] for s in splits])
        ax.barh(
            [names[s] for s in splits],
            vals,
            left=left,
            color=color,
            label=SHORT[cls].replace("\n", " "),
        )
        left += vals
    for i in range(len(splits)):
        ax.text(left[i] + 15, i, str(int(left[i])), va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Number of cases")
    ax.set_xlim(0, 1450)
    ax.set_title("Figure 1. Dataset composition by split and class")
    ax.legend(ncol=3, fontsize=8, loc="lower right")
    savefig("fig1_dataset.png")


def fig_reliability(meta: dict, held: dict) -> None:
    """Reliability diagrams for cross-validation and the held-out split."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, rows, title in (
        (axes[0], meta["cv_reliability"], "Cross-validation (train+val, 1,520 cases)"),
        (axes[1], held["heldout"]["classifier"]["reliability"], "Held-out test (218 cases)"),
    ):
        ax.plot([0, 1], [0, 1], "--", color=COLORS["grey"], label="perfect calibration")
        xs = [r["confidence"] for r in rows]
        ys = [r["accuracy"] for r in rows]
        sizes = [20 + r["count"] * 0.6 for r in rows]
        ax.scatter(xs, ys, s=sizes, color=COLORS["v2"], alpha=0.8, label="confidence bin")
        ax.plot(xs, ys, color=COLORS["v2"], alpha=0.5)
        ax.set_xlabel("Predicted probability of the top class")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0.2, 1.02)
        ax.set_ylim(0.0, 1.02)
    axes[0].set_ylabel("Observed accuracy")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Figure 7. Reliability: dot area is proportional to cases in the bin", fontsize=10)
    savefig("fig7_reliability.png")


def fig_coverage(meta: dict, held: dict, held3: dict) -> None:
    """Wrong-specialist rate against coverage as p_min varies."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    cv = meta["cv_coverage_curve"]
    axes[0].plot(
        [r["coverage"] * 100 for r in cv],
        [r["wrong_specialist_rate"] * 100 for r in cv],
        color=COLORS["v2"],
    )
    chosen = next(r for r in cv if abs(r["p_min"] - meta["recommended_policy"]["p_min"]) < 1e-9)
    axes[0].scatter(
        [chosen["coverage"] * 100], [chosen["wrong_specialist_rate"] * 100], color="black", zorder=3
    )
    axes[0].annotate(
        f"chosen p_min = {chosen['p_min']}",
        (chosen["coverage"] * 100, chosen["wrong_specialist_rate"] * 100),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=8,
    )
    axes[0].axhline(1.0, ls=":", color=COLORS["grey"])
    axes[0].set_title("Cross-validation (used to choose p_min)", fontsize=9)
    for rep, key, label in (
        (held, "v2", "classifier (bge-small)"),
        (held3, "v3", "classifier (bge-base)"),
    ):
        curve = rep["heldout"]["classifier"]["coverage_curve"]
        axes[1].plot(
            [r["coverage"] * 100 for r in curve],
            [r["wrong_specialist_rate"] * 100 for r in curve],
            "o-",
            color=COLORS[key],
            label=label,
        )
    sim = held["heldout"]["similarity"]
    axes[1].scatter(
        [(1 - sim["fallback_rate"]) * 100],
        [sim["wrong_specialist_rate"] * 100],
        marker="s",
        s=70,
        color=COLORS["similarity"],
        label="similarity router (v2 thresholds)",
        zorder=3,
    )
    axes[1].axhline(1.0, ls=":", color=COLORS["grey"])
    axes[1].set_title("Held-out test (218 cases), varying p_min", fontsize=9)
    axes[1].set_ylim(-0.1, 4.2)
    axes[1].legend(fontsize=8, loc="center left")
    for ax in axes:
        ax.set_xlabel("Coverage: % of patients sent to a specialist")
        ax.set_ylabel("Wrong-specialist rate (%)")
    fig.suptitle("Figure 8. Trade-off between coverage and mistakes", fontsize=10)
    savefig("fig8_coverage.png")


def fig_comparison(report: dict, report3: dict, split: str, title: str, name: str) -> None:
    """Grouped bars comparing routers on clean, typo and chatty versions of a split."""
    conditions = [
        (split, "Clean"),
        (f"{split}_typos", "With typos"),
        (f"{split}_filler", "Chatty wrapper"),
    ]
    metrics = [
        ("top1_accuracy", "Acceptable choice (higher is better)"),
        ("fallback_rate", "Sent to General Medicine (lower is better)"),
        ("wrong_specialist_rate", "Wrong specialist (lower is better)"),
    ]
    series = [
        ("similarity", "similarity (v2 thresholds)", lambda c: report[c]["similarity"]),
        ("v2", "classifier (bge-small)", lambda c: report[c]["classifier"]),
        ("v3", "classifier (bge-base)", lambda c: report3[c]["classifier"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    width = 0.27
    for ax, (key, mtitle) in zip(axes, metrics, strict=True):
        for j, (ckey, label, get) in enumerate(series):
            vals = [get(c)[key] * 100 for c, _ in conditions]
            bars = ax.bar(
                np.arange(3) + (j - 1) * width, vals, width, color=COLORS[ckey], label=label
            )
            for bar, v in zip(bars, vals, strict=True):
                ax.annotate(
                    f"{v:.1f}",
                    (bar.get_x() + bar.get_width() / 2, v),
                    textcoords="offset points",
                    xytext=(0, 2),
                    ha="center",
                    fontsize=6.5,
                )
        ax.set_xticks(range(3), [label for _, label in conditions], fontsize=8)
        ax.set_title(mtitle, fontsize=9)
        ax.set_ylabel("%")
    axes[0].set_ylim(70, 100)
    axes[1].set_ylim(0, 75)
    axes[2].set_ylim(0, 5)
    axes[2].legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontsize=10)
    savefig(name)


def _cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    """Mean cross-entropy of softmax(logits) against the true classes.

    Args:
        logits: ``(n, k)`` scores.
        y: Class indices.

    Returns:
        The mean negative log-likelihood.
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(y)), y].mean())


def training_curves(meta: dict) -> dict:
    """Optimization and learning curves of the released configuration (train-only fit, val scored).

    Args:
        meta: Metadata of the released artifact.

    Returns:
        The curve data.
    """
    embedder = get_embedder()
    c = meta["hyperparameters"]["C"]
    scale = meta["hyperparameters"]["age_scale"]
    train, val = load_split("train"), load_split("val")
    y_tr, y_va = _label_indices(train), _label_indices(val)
    aug = [perturb(train, kind, seed=1) for kind in KINDS]
    x_tr = _features(embed_cases(train, embedder), train, scale)
    x_aug = [_features(embed_cases(a, embedder), a, scale) for a in aug]
    x_va = _features(embed_cases(val, embedder), val, scale)
    x_fit = np.concatenate([x_tr, *x_aug])
    y_fit = np.tile(y_tr, 1 + len(x_aug))
    iterations = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 300]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for k in iterations:
            model = LogisticRegression(C=c, max_iter=k).fit(x_fit, y_fit)
            lt, lv = model.decision_function(x_fit), model.decision_function(x_va)
            penalty = float((model.coef_**2).sum()) / (2 * c * len(y_fit))
            rows.append(
                {
                    "iteration": k,
                    "train_ce": _cross_entropy(lt, y_fit),
                    "objective": _cross_entropy(lt, y_fit) + penalty,
                    "val_ce": _cross_entropy(lv, y_va),
                    "train_acc": float((lt.argmax(axis=1) == y_fit).mean()),
                    "val_acc": float((lv.argmax(axis=1) == y_va).mean()),
                }
            )
        final = LogisticRegression(C=c, max_iter=3000).fit(x_fit, y_fit)
        converged_at = int(np.max(final.n_iter_))
        families = np.array([case.family for case in train])
        order = np.unique(families)
        np.random.default_rng(0).shuffle(order)
        learning = []
        for frac in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            keep = np.isin(families, order[: max(2, int(round(frac * len(order))))])
            xs = np.concatenate([x_tr[keep], *(a[keep] for a in x_aug)])
            ys = np.tile(y_tr[keep], 1 + len(x_aug))
            model = LogisticRegression(C=c, max_iter=3000).fit(xs, ys)
            learning.append(
                {
                    "cases": int(keep.sum()),
                    "rows": int(len(ys)),
                    "train_ce": _cross_entropy(model.decision_function(xs), ys),
                    "val_ce": _cross_entropy(model.decision_function(x_va), y_va),
                    "val_acc": float((model.decision_function(x_va).argmax(axis=1) == y_va).mean()),
                }
            )

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    its = [r["iteration"] for r in rows]
    axes[0].plot(its, [r["train_ce"] for r in rows], color=COLORS["v2"], label="training")
    axes[0].plot(its, [r["val_ce"] for r in rows], color=COLORS["similarity"], label="validation")
    axes[0].plot(
        its, [r["objective"] for r in rows], ":", color=COLORS["grey"], label="training + penalty"
    )
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(its, [r["train_acc"] * 100 for r in rows], color=COLORS["v2"], label="training")
    axes[1].plot(
        its, [r["val_acc"] * 100 for r in rows], color=COLORS["similarity"], label="validation"
    )
    axes[1].set_ylabel("Accuracy over the six classes (%)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Optimizer iterations (L-BFGS)")
        ax.axvline(converged_at, ls=":", color="black", alpha=0.5)
    fig.suptitle(
        f"Figure 3. Training curves (train split only; converged after {converged_at} iterations)",
        fontsize=10,
    )
    savefig("fig3_training_curves.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(
        [r["cases"] for r in learning],
        [r["train_ce"] for r in learning],
        "o-",
        color=COLORS["v2"],
        label="training",
    )
    ax.plot(
        [r["cases"] for r in learning],
        [r["val_ce"] for r in learning],
        "o-",
        color=COLORS["similarity"],
        label="validation",
    )
    ax.set_xlabel("Original training cases used (each trained with 2 perturbed copies)")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Figure 4. Learning curve", fontsize=10)
    ax.legend(fontsize=8)
    savefig("fig4_learning_curve.png")
    return {"converged_iterations": converged_at, "optimization": rows, "learning": learning}


def fig_sensitivity(sens: dict, meta: dict) -> None:
    """Four-panel summary of the hyperparameter sensitivity study."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7))
    cs = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    ages = [0.4, 0.8, 1.2, 1.5, 2.0]
    grid = np.array([[sens["grid"][f"C={c},age={a}"]["log_loss"] for c in cs] for a in ages])
    ax = axes[0, 0]
    im = ax.imshow(grid, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(cs)), cs, fontsize=7)
    ax.set_yticks(range(len(ages)), ages, fontsize=7)
    ax.set_xlabel("C (larger = weaker regularization)")
    ax.set_ylabel("Age weight")
    ax.set_title("(a) C and age weight: cross-validated log loss", fontsize=9)
    for i in range(len(ages)):
        for j in range(len(cs)):
            ax.text(
                j, i, f"{grid[i, j]:.3f}"[1:], ha="center", va="center", fontsize=6, color="white"
            )
    fig.colorbar(im, ax=ax, fraction=0.04)

    def bars(ax, block: dict, title: str, used: str | None = None) -> None:
        """Horizontal bars of log loss for named variants."""
        names = [n for n, v in block.items() if "log_loss" in v]
        vals = [block[n]["log_loss"] for n in names]
        colors = [COLORS["v2"] if (used and used in n) else COLORS["grey"] for n in names]
        ax.barh(names, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7)
        ax.set_xlim(min(vals) - 0.04, max(vals) + 0.05)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("Cross-validated log loss (lower is better)")
        ax.set_title(title, fontsize=9)

    bars(axes[0, 1], sens["augmentation"], "(b) Augmentation", "(used)")
    bars(axes[1, 0], sens["age_bands"], "(c) Age encoding", "(used)")
    emb = {k: v for k, v in sens["embedding_model"].items()}
    bars(axes[1, 1], emb, "(d) Embedding model", "(384, used)")
    fig.suptitle(
        "Figure 5. Hyperparameter sensitivity (grouped 5-fold cross-validation, 1,520 cases)",
        fontsize=10,
    )
    savefig("fig5_sensitivity.png")


def fig_confusion(held: dict) -> None:
    """Confusion matrix of the classifier decisions on the held-out split."""
    chosen = ["general_medicine", "pediatrics", "dermatology", "ent", "orthopedics"]
    matrix = np.zeros((len(CLASSES), len(chosen)))
    for key, count in held["heldout"]["classifier"]["confusion"].items():
        label, got = key.split(" -> ")
        matrix[CLASSES.index(label), chosen.index(got)] = count
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(chosen)), [SHORT[c] for c in chosen], fontsize=8)
    ax.set_yticks(range(len(CLASSES)), [SHORT[c] for c in CLASSES], fontsize=8)
    ax.set_xlabel("Routed to")
    ax.set_ylabel("True class")
    ax.set_title("Figure 9. Where held-out cases were routed (bge-small classifier)", fontsize=10)
    savefig("fig9_confusion.png")


def fig_scaling(meta2: dict, meta3: dict) -> None:
    """Cross-validated log loss and accuracy by configuration."""
    names = ["Round 1\n812 cases", "Round 2\n1,520 cases", "Round 2\n+ bge-base"]
    loss = [ROUND1_CV["log_loss"], meta2["grid"][0]["log_loss"], 0.0]
    best2 = min(meta2["grid"], key=lambda r: r["log_loss"])
    best3 = min(meta3["grid"], key=lambda r: r["log_loss"])
    loss = [ROUND1_CV["log_loss"], best2["log_loss"], best3["log_loss"]]
    acc = [ROUND1_CV["accuracy"], best2["accuracy"], best3["accuracy"]]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    colors = [COLORS["grey"], COLORS["v2"], COLORS["v3"]]
    for ax, vals, label, fmt in (
        (axes[0], loss, "Cross-validated log loss (lower is better)", "{:.3f}"),
        (axes[1], [a * 100 for a in acc], "Cross-validated accuracy, 6 classes (%)", "{:.1f}"),
    ):
        ax.bar(names, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylim(0, 0.6)
    axes[1].set_ylim(70, 95)
    fig.suptitle("Figure 2. Effect of more data and a larger embedding model", fontsize=10)
    savefig("fig2_scaling.png")


def fig_similarity_configs(sim: dict, held: dict, held3: dict, dev: dict, dev3: dict) -> None:
    """Similarity router with both embeddings and thresholds, next to the two classifiers."""
    configs = [
        ("Similarity\nbge-small\nv2 thresholds", "similarity", sim["bge-small"]["v2_thresholds"]),
        ("Similarity\nbge-small\nre-tuned", "similarity", sim["bge-small"]["retuned_thresholds"]),
        ("Similarity\nbge-base\nv2 thresholds", "similarity", sim["bge-base"]["v2_thresholds"]),
        ("Similarity\nbge-base\nre-tuned", "similarity", sim["bge-base"]["retuned_thresholds"]),
        ("Classifier\nbge-small", "v2", None),
        ("Classifier\nbge-base", "v3", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for row, (split, small_rep, base_rep) in enumerate(
        (("heldout", held, held3), ("dev_test", dev, dev3))
    ):
        for col, (key, title) in enumerate(
            (
                ("top1_accuracy", "Acceptable choice (higher is better)"),
                ("fallback_rate", "Sent to General Medicine (lower is better)"),
                ("wrong_specialist_rate", "Wrong specialist (lower is better)"),
            )
        ):
            ax = axes[row, col]
            vals = []
            for _, _, block in configs[:4]:
                vals.append(block[split][key] * 100)
            report_key = "heldout" if split == "heldout" else "test"
            vals.append(small_rep[report_key]["classifier"][key] * 100)
            vals.append(base_rep[report_key]["classifier"][key] * 100)
            colors = [COLORS["similarity"]] * 4 + [COLORS["v2"], COLORS["v3"]]
            bars = ax.bar(range(6), vals, color=colors)
            for bar, v in zip(bars, vals, strict=True):
                ax.annotate(
                    f"{v:.1f}",
                    (bar.get_x() + bar.get_width() / 2, v),
                    textcoords="offset points",
                    xytext=(0, 2),
                    ha="center",
                    fontsize=7,
                )
            ax.set_xticks(range(6), [c[0] for c in configs], fontsize=6.5)
            ax.set_title(f"{'Held-out' if split == 'heldout' else 'Dev test'}: {title}", fontsize=8)
            ax.set_ylabel("%")
    fig.suptitle(
        "Figure 11. Similarity router, each embedding and threshold set, against the classifiers",
        fontsize=10,
    )
    savefig("fig11_similarity_configs.png")


def fig_frontier(sim: dict, held: dict, held3: dict) -> None:
    """Best coverage versus mistakes of the similarity router, against the classifiers."""

    def envelope(points: list[list[float]]) -> tuple[list[float], list[float]]:
        """Lowest wrong rate achievable at each coverage or higher."""
        pts = sorted((c * 100, w * 100) for c, w in points)
        xs, ys = [], []
        for i, (c, _) in enumerate(pts):
            xs.append(c)
            ys.append(min(w for cc, w in pts[i:]))
        return xs, ys

    fig, ax = plt.subplots(figsize=(7, 4.4))
    for model, color, label in (
        ("bge-small", "#d9a09f", "similarity, bge-small, best thresholds"),
        ("bge-base", COLORS["similarity"], "similarity, bge-base, best thresholds"),
    ):
        xs, ys = envelope(sim[model]["frontier"]["heldout"])
        ax.step(xs, ys, where="post", color=color, label=label)
    for rep, key, label in (
        (held, "v2", "classifier, bge-small, varying p_min"),
        (held3, "v3", "classifier, bge-base, varying p_min"),
    ):
        curve = rep["heldout"]["classifier"]["coverage_curve"]
        ax.plot(
            [r["coverage"] * 100 for r in curve],
            [r["wrong_specialist_rate"] * 100 for r in curve],
            "o-",
            color=COLORS[key],
            label=label,
        )
    ax.axhline(1.0, ls=":", color=COLORS["grey"])
    ax.set_xlabel("Coverage: % of patients sent to a specialist")
    ax.set_ylabel("Wrong-specialist rate (%)")
    ax.set_xlim(20, 65)
    ax.set_ylim(-0.1, 4)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title(
        "Figure 12. Held-out: the similarity router, even with the best possible\n"
        "thresholds chosen on the test itself, against the classifiers",
        fontsize=9,
    )
    savefig("fig12_frontier.png")


def bootstrap() -> dict:
    """Paired bootstrap of router differences on the held-out and development test splits.

    Returns:
        Summary numbers per split and metric, and the per-case errors of each router.
    """
    entries = entries_from_config(
        yaml.safe_load((get_settings().config_dir / "specialties.yaml").read_text())["specialties"]
    )
    small = RouterModel.load(REPO_ROOT / "models" / "routing_classifier.v2")
    base = RouterModel.load(REPO_ROOT / "models" / "routing_classifier.v3")
    emb_small = get_embedder()
    emb_base = FastEmbedder("BAAI/bge-base-en-v1.5")
    result: dict = {}
    for split in ("heldout", "test"):
        cases = load_split(split)
        with get_session_factory()() as db:
            sim = similarity_decisions(db, cases)
        d_small = classifier_decisions(
            cases,
            classifier_probabilities(small, cases, emb_small),
            small.classes,
            entries,
            p_min=0.81,
            delta_include=0.05,
        )
        d_base = classifier_decisions(
            cases,
            classifier_probabilities(base, cases, emb_base),
            base.classes,
            entries,
            p_min=0.76,
            delta_include=0.05,
        )

        def per_case(decisions: list[tuple[str, str]], cases=cases) -> dict[str, np.ndarray]:
            """Per-case indicators for each metric."""
            ok = np.array(
                [c in case.acceptable for case, (c, _) in zip(cases, decisions, strict=True)]
            )
            fb = np.array([o == "default_specialty" for _, o in decisions])
            return {
                "top1": ok.astype(float),
                "fallback": fb.astype(float),
                "wrong": ((~fb) & (~ok)).astype(float),
            }

        arrays = {
            "similarity": per_case(sim),
            "bge_small": per_case(d_small),
            "bge_base": per_case(d_base),
        }
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(cases), size=(10000, len(cases)))
        block: dict = {"n_cases": len(cases)}
        for key in ("top1", "fallback", "wrong"):
            block[key] = {
                name: {"rate": float(a[key].mean()), "count": int(a[key].sum())}
                for name, a in arrays.items()
            }
            for other in ("bge_small", "bge_base"):
                diff = arrays[other][key] - arrays["similarity"][key]
                boot = diff[idx].mean(axis=1)
                block[key][f"{other}_minus_similarity"] = {
                    "difference": float(diff.mean()),
                    "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                }
        errors = {}
        for name, decisions in (("similarity", sim), ("bge_small", d_small), ("bge_base", d_base)):
            errors[name] = [
                {"id": c.id, "concern": c.concern, "label": primary_label(c), "chosen": chosen}
                for c, (chosen, outcome) in zip(cases, decisions, strict=True)
                if outcome != "default_specialty" and chosen not in c.acceptable
            ]
        block["wrong_specialist_cases"] = errors
        oos = [i for i, c in enumerate(cases) if primary_label(c) == "out_of_scope"]
        spec = [
            i
            for i, c in enumerate(cases)
            if primary_label(c) not in ("general_medicine", "out_of_scope")
        ]
        block["out_of_scope_cases"] = len(oos)
        block["specialist_cases"] = len(spec)
        for name, decisions in (("similarity", sim), ("bge_small", d_small), ("bge_base", d_base)):
            block.setdefault("out_of_scope_to_specialist", {})[name] = int(
                sum(decisions[i][1] != "default_specialty" for i in oos)
            )
            block.setdefault("specialist_cases_sent_to_default", {})[name] = int(
                sum(decisions[i][1] == "default_specialty" for i in spec)
            )
        result[split] = block
    return result


def main() -> None:
    """Generate every figure and the JSON summaries."""
    meta2 = json.loads((REPO_ROOT / "models" / "routing_classifier.v2.json").read_text())[
        "metadata"
    ]
    meta3 = json.loads((REPO_ROOT / "models" / "routing_classifier.v3.json").read_text())[
        "metadata"
    ]
    held = latest("routing-compare-heldout-both-routing_classifier.v2-*.json")
    held3 = latest("routing-compare-heldout-classifier-routing_classifier.v3-*.json")
    dev = latest("routing-compare-test-both-routing_classifier.v2-*.json")
    dev3 = latest("routing-compare-test-classifier-routing_classifier.v3-*.json")
    sens = json.loads((REPORTS / "router_hparam_sensitivity.json").read_text())
    sim = json.loads((REPORTS / "router_similarity_study.json").read_text())
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig_dataset()
    fig_reliability(meta2, held)
    fig_coverage(meta2, held, held3)
    fig_comparison(
        held,
        held3,
        "heldout",
        "Figure 6. The routers on the 218 held-out test cases and two perturbed copies",
        "fig6_heldout.png",
    )
    fig_comparison(
        dev,
        dev3,
        "test",
        "Figure 10. The routers on the 200 development test cases (seen before)",
        "fig10_devtest.png",
    )
    fig_sensitivity(sens, meta2)
    fig_confusion(held)
    fig_scaling(meta2, meta3)
    fig_similarity_configs(sim, held, held3, dev, dev3)
    fig_frontier(sim, held, held3)
    curves = training_curves(meta2)
    (REPORTS / "router_training_curves.json").write_text(json.dumps(curves, indent=2) + "\n")
    stats = bootstrap()
    (REPORTS / "router_bootstrap.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(
        json.dumps(
            {k: {m: v[m] for m in ("top1", "fallback", "wrong")} for k, v in stats.items()},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
