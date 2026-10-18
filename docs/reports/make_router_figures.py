"""Regenerate the figures and bootstrap numbers of the trained-router report.

Run from the repository root with ``uv run --with matplotlib python docs/reports/make_router_figures.py``.
It reads ``models/routing_classifier.v1.json``, the committed comparison report in ``eval/reports``
and recomputes the per-case decisions of both routers on the test split for a paired bootstrap.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from clinic_agent.config import REPO_ROOT, get_settings
from clinic_agent.db.engine import get_session_factory
from clinic_agent.evaluation.cases import load_split, primary_label
from clinic_agent.evaluation.router_eval import (
    classifier_probabilities,
    load_policy,
    similarity_decisions,
)
from clinic_agent.matching.classifier import RouterModel
from clinic_agent.matching.embeddings import get_embedder
from clinic_agent.training.augment import perturb
from clinic_agent.training.dataset import CLASSES
from clinic_agent.training.metrics import classifier_decisions, entries_from_config

OUT = REPO_ROOT / "docs" / "reports" / "figures"
REPORT = sorted((REPO_ROOT / "eval" / "reports").glob("routing-compare-routing.v3-both-*.json"))[-1]
COLORS = {"similarity": "#c0504d", "classifier": "#2a6f97", "grey": "#8a8a8a"}
SHORT = {
    "general_medicine": "General\nMedicine",
    "pediatrics": "Pediatrics",
    "dermatology": "Dermatology",
    "ent": "ENT",
    "orthopedics": "Orthopedics",
    "out_of_scope": "Out of\nscope",
}

# Ablation numbers recorded while developing the model (grouped 5-fold cross-validation over
# train+val; fallback rate at the smallest p_min with at most 1% wrong-specialist cases).
ABLATION = {
    "Logistic regression\n(baseline)": {"orig": 0.5185, "typos": 0.6022, "filler": 0.5406},
    "+ typo/chatty\naugmentation": {"orig": 0.5296, "typos": 0.5813, "filler": 0.5246},
    "+ example-phrase\nsimilarity features": {"orig": 0.5099, "typos": 0.5911, "filler": 0.5554},
    "+ char n-gram\nTF-IDF (aug)": {"orig": 0.5185, "typos": 0.5628, "filler": 0.5271},
    "Small neural net\n(aug)": {"orig": 0.5357, "typos": 0.5850, "filler": 0.5345},
}
# First test-split run, before augmentation was added (recorded; the report file was replaced).
FIRST_RUN = {"clean": (93.0, 42.5, 1.0), "typos": (93.0, 43.5, 0.5), "filler": (85.5, 53.0, 0.0)}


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
    counts = {s: {c: 0 for c in CLASSES} for s in ("train", "val", "test")}
    for split in counts:
        for case in load_split(split):
            counts[split][primary_label(case)] += 1
    fig, ax = plt.subplots(figsize=(7, 3.6))
    palette = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#9d9d9d"]
    left = np.zeros(3)
    for color, cls in zip(palette, CLASSES, strict=True):
        vals = np.array([counts[s][cls] for s in counts])
        ax.barh(list(counts), vals, left=left, color=color, label=SHORT[cls].replace("\n", " "))
        left += vals
    for i, s in enumerate(counts):
        ax.text(left[i] + 6, i, str(int(left[i])), va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Number of cases")
    ax.set_title("Figure 1. Dataset composition by split and class")
    ax.legend(ncol=3, fontsize=8, loc="lower right")
    ax.set_xlim(0, 1000)
    savefig("fig1_dataset.png")


def fig_reliability(meta: dict, report: dict) -> None:
    """Reliability diagrams for cross-validation and the test split."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, rows, title in (
        (axes[0], meta["cv_reliability"], "Cross-validation (train+val, 812 cases)"),
        (axes[1], report["test"]["classifier"]["reliability"], "Test split (200 cases)"),
    ):
        ax.plot([0, 1], [0, 1], "--", color=COLORS["grey"], label="perfect calibration")
        xs = [r["confidence"] for r in rows]
        ys = [r["accuracy"] for r in rows]
        sizes = [20 + r["count"] * 0.8 for r in rows]
        ax.scatter(xs, ys, s=sizes, color=COLORS["classifier"], alpha=0.8, label="confidence bin")
        ax.plot(xs, ys, color=COLORS["classifier"], alpha=0.5)
        ax.set_xlabel("Predicted probability of the top class")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0.2, 1.02)
        ax.set_ylim(0.0, 1.02)
    axes[0].set_ylabel("Observed accuracy")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        "Figure 2. Reliability: dot area is proportional to the number of cases in the bin",
        fontsize=10,
    )
    savefig("fig2_reliability.png")


def fig_coverage(meta: dict, report: dict) -> None:
    """Wrong-specialist rate against coverage as p_min varies."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    cv = meta["cv_coverage_curve"]
    test = report["test"]["classifier"]["coverage_curve"]
    axes[0].plot(
        [r["coverage"] * 100 for r in cv],
        [r["wrong_specialist_rate"] * 100 for r in cv],
        color=COLORS["classifier"],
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
    sim = report["test"]["similarity"]
    axes[1].plot(
        [r["coverage"] * 100 for r in test],
        [r["wrong_specialist_rate"] * 100 for r in test],
        "o-",
        color=COLORS["classifier"],
        label="classifier, varying p_min",
    )
    axes[1].scatter(
        [(1 - sim["fallback_rate"]) * 100],
        [sim["wrong_specialist_rate"] * 100],
        marker="s",
        s=70,
        color=COLORS["similarity"],
        label="similarity router (v2)",
        zorder=3,
    )
    axes[1].axhline(1.0, ls=":", color=COLORS["grey"])
    axes[1].set_title("Test split (200 cases)", fontsize=9)
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Coverage: % of patients sent to a specialist")
        ax.set_ylabel("Wrong-specialist rate (%)")
    fig.suptitle("Figure 3. Trade-off between coverage and mistakes", fontsize=10)
    savefig("fig3_coverage.png")


def fig_robustness(report: dict) -> None:
    """Grouped bars comparing routers on clean, typo and chatty text."""
    conditions = [
        ("test", "Clean"),
        ("test_typos", "With typos"),
        ("test_filler", "Chatty wrapper"),
    ]
    metrics = [
        ("top1_accuracy", "Acceptable choice (higher is better)"),
        ("fallback_rate", "Sent to General Medicine (lower is better)"),
        ("wrong_specialist_rate", "Wrong specialist (lower is better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    width = 0.36
    for ax, (key, title) in zip(axes, metrics, strict=True):
        for j, router in enumerate(("similarity", "classifier")):
            vals = [report[c][router][key] * 100 for c, _ in conditions]
            bars = ax.bar(
                np.arange(3) + (j - 0.5) * width,
                vals,
                width,
                color=COLORS[router],
                label="similarity (v2)" if router == "similarity" else "classifier (v3)",
            )
            for bar, v in zip(bars, vals, strict=True):
                ax.annotate(
                    f"{v:.1f}",
                    (bar.get_x() + bar.get_width() / 2, v),
                    textcoords="offset points",
                    xytext=(0, 2),
                    ha="center",
                    fontsize=7,
                )
        ax.set_xticks(range(3), [label for _, label in conditions], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("%")
    axes[0].set_ylim(80, 100)
    axes[1].set_ylim(0, 60)
    axes[2].set_ylim(0, 3)
    axes[2].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Figure 4. The two routers on the 200 test cases and two perturbed copies", fontsize=10
    )
    savefig("fig4_comparison.png")


def fig_ablation() -> None:
    """Cross-validated fallback of model variants on clean, typo and chatty text."""
    fig, ax = plt.subplots(figsize=(9, 3.9))
    names = list(ABLATION)
    width = 0.26
    for j, (key, label, color) in enumerate(
        (
            ("orig", "clean text", "#2a6f97"),
            ("typos", "with typos", "#e0a030"),
            ("filler", "chatty wrapper", "#7a9a5a"),
        )
    ):
        vals = [ABLATION[n][key] * 100 for n in names]
        ax.bar(np.arange(len(names)) + (j - 1) * width, vals, width, label=label, color=color)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_ylim(45, 65)
    ax.set_ylabel("% sent to General Medicine\n(at <= 1% wrong specialist)")
    ax.legend(fontsize=8)
    ax.set_title(
        "Figure 5. Model variants compared by cross-validation (lower is better)", fontsize=10
    )
    savefig("fig5_ablation.png")


def fig_confusion(report: dict) -> None:
    """Confusion matrix of the classifier decisions on the test split."""
    chosen = ["general_medicine", "pediatrics", "dermatology", "ent", "orthopedics"]
    matrix = np.zeros((len(CLASSES), len(chosen)))
    for key, count in report["test"]["classifier"]["confusion"].items():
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
    ax.set_title("Figure 6. Where test cases were routed (counts; shade = row share)", fontsize=10)
    savefig("fig6_confusion.png")


def bootstrap(report_path: Path) -> dict:
    """Paired bootstrap of router differences on the test split.

    Args:
        report_path: Unused placeholder for provenance; decisions are recomputed.

    Returns:
        Mean difference and 95% interval for each metric, plus error counts.
    """
    policy = load_policy("routing_policy.v3.yaml")
    embedder = get_embedder()
    entries = entries_from_config(
        yaml.safe_load((get_settings().config_dir / "specialties.yaml").read_text())["specialties"]
    )
    model = RouterModel.load(REPO_ROOT / policy.router.artifact)
    cases = load_split("test")
    with get_session_factory()() as db:
        sim = similarity_decisions(db, cases)
    probs = classifier_probabilities(model, cases, embedder)
    clf = classifier_decisions(
        cases,
        probs,
        model.classes,
        entries,
        p_min=policy.router.p_min,
        delta_include=policy.router.delta_include,
    )

    def per_case(decisions: list[tuple[str, str]]) -> dict[str, np.ndarray]:
        """Per-case indicators for each metric."""
        ok = np.array([c in case.acceptable for case, (c, _) in zip(cases, decisions, strict=True)])
        fb = np.array([o == "default_specialty" for _, o in decisions])
        return {
            "top1": ok.astype(float),
            "fallback": fb.astype(float),
            "wrong": ((~fb) & (~ok)).astype(float),
        }

    a, b = per_case(sim), per_case(clf)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(cases), size=(10000, len(cases)))
    result = {"n_cases": len(cases)}
    for key in a:
        diff = b[key] - a[key]
        boot = diff[idx].mean(axis=1)
        result[key] = {
            "similarity": float(a[key].mean()),
            "classifier": float(b[key].mean()),
            "difference_classifier_minus_similarity": float(diff.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "similarity_count": int(a[key].sum()),
            "classifier_count": int(b[key].sum()),
        }
    only_sim_wrong = [
        c.id for c, x, y in zip(cases, a["wrong"], b["wrong"], strict=True) if x and not y
    ]
    only_clf_wrong = [
        c.id for c, x, y in zip(cases, a["wrong"], b["wrong"], strict=True) if y and not x
    ]
    both_wrong = [c.id for c, x, y in zip(cases, a["wrong"], b["wrong"], strict=True) if x and y]
    result["wrong_specialist_cases"] = {
        "only_similarity": only_sim_wrong,
        "only_classifier": only_clf_wrong,
        "both": both_wrong,
    }
    # Out-of-scope cases sent to a specialist.
    oos = [i for i, c in enumerate(cases) if primary_label(c) == "out_of_scope"]
    result["out_of_scope_cases"] = len(oos)
    result["out_of_scope_to_specialist"] = {
        "similarity": int(sum(sim[i][1] != "default_specialty" for i in oos)),
        "classifier": int(sum(clf[i][1] != "default_specialty" for i in oos)),
    }
    # Fallbacks of specialist cases (cost side).
    spec = [
        i
        for i, c in enumerate(cases)
        if primary_label(c) not in ("general_medicine", "out_of_scope")
    ]
    result["specialist_cases"] = len(spec)
    result["specialist_cases_sent_to_default"] = {
        "similarity": int(sum(sim[i][1] == "default_specialty" for i in spec)),
        "classifier": int(sum(clf[i][1] == "default_specialty" for i in spec)),
    }
    return result


def main() -> None:
    """Generate every figure and write the bootstrap summary."""
    meta = json.loads((REPO_ROOT / "models" / "routing_classifier.v1.json").read_text())["metadata"]
    report = json.loads(REPORT.read_text())
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig_dataset()
    fig_reliability(meta, report)
    fig_coverage(meta, report)
    fig_robustness(report)
    fig_ablation()
    fig_confusion(report)
    stats = bootstrap(REPORT)
    (REPO_ROOT / "docs" / "reports" / "router_bootstrap.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
