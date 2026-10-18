"""Hyperparameter sensitivity of the router classifier by grouped cross-validation.

Run from the repository root: ``uv run python docs/reports/hparam_sensitivity.py``. Everything is
scored on the train+val cases only (family-grouped 5-fold cross-validation); the test splits are
never touched. Output: ``docs/reports/router_hparam_sensitivity.json``.
"""

from __future__ import annotations

import json

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

from clinic_agent.config import REPO_ROOT, get_settings
from clinic_agent.evaluation.cases import load_split
from clinic_agent.matching.classifier import AGE_FEATURES
from clinic_agent.matching.embeddings import FastEmbedder
from clinic_agent.training import train as T
from clinic_agent.training.augment import perturb
from clinic_agent.training.dataset import CLASSES
from clinic_agent.training.metrics import coverage_curve, entries_from_config

OUT = REPO_ROOT / "docs" / "reports" / "router_hparam_sensitivity.json"
cases = load_split("train") + load_split("val")
y = T._label_indices(cases)
groups = np.array([c.family for c in cases])
folds = T._folds(y, groups, 0)
entries = entries_from_config(
    yaml.safe_load((get_settings().config_dir / "specialties.yaml").read_text())["specialties"]
)


def age_block(edges: tuple[int, ...], scale: float) -> np.ndarray:
    """One-hot age bands for custom band edges.

    Args:
        edges: Band edges in years.
        scale: Weight of the age features.

    Returns:
        An ``(n, len(edges) + 1)`` array.
    """
    out = np.zeros((len(cases), len(edges) + 1), dtype=np.float32)
    for i, case in enumerate(cases):
        out[i, int(np.searchsorted(edges, int(case.age), side="right"))] = scale
    return out


def run(embed, *, c, scale, aug_kinds, edges=(2, 12, 18, 65), class_weight=None, aug_seeds=(1,)):
    """Cross-validate one configuration.

    Args:
        embed: Function mapping a list of cases to an embedding matrix.
        c: Regularization parameter.
        scale: Age weight.
        aug_kinds: Perturbation kinds used for augmentation.
        edges: Age band edges.
        class_weight: ``None`` or ``"balanced"``.
        aug_seeds: Seeds of the perturbed copies (more seeds, more copies).

    Returns:
        Log loss, accuracy and the fallback rate at the smallest ``p_min`` with at most 1% wrong
        specialist.
    """
    base = embed(cases)
    x = np.concatenate([base, age_block(edges, scale)], axis=1)
    aug = []
    for kind in aug_kinds:
        for seed in aug_seeds:
            variant = perturb(cases, kind, seed=seed)
            aug.append(np.concatenate([embed(variant), age_block(edges, scale)], axis=1))
    logits = np.zeros((len(y), len(CLASSES)))
    for train, held in folds:
        xs, ys = T._with_augmented(x, y, aug, train)
        model = LogisticRegression(C=c, max_iter=3000, class_weight=class_weight).fit(xs, ys)
        logits[held] = model.decision_function(x[held])
    probs = T._softmax(logits)
    curve = coverage_curve(
        cases, probs, list(CLASSES), entries, delta_include=0.05, grid=T.P_MIN_GRID
    )
    feasible = [r for r in curve if r["wrong_specialist_rate"] <= 0.01]
    best = min(feasible, key=lambda r: r["p_min"]) if feasible else None
    return {
        "log_loss": round(T._nll(probs, y), 4),
        "accuracy": round(float((probs.argmax(axis=1) == y).mean()), 4),
        "fallback_at_1pct_wrong": best["fallback_rate"] if best else None,
        "p_min": best["p_min"] if best else None,
    }


def make_embedder(model_name: str, prefix: bool):
    """Return a caching embed function for an embedding model.

    Args:
        model_name: fastembed model id.
        prefix: Whether to use the retrieval query prefix (BGE models).

    Returns:
        A function embedding a list of cases.
    """
    embedder = FastEmbedder(model_name)
    cache: dict[str, np.ndarray] = {}

    def embed(cs):
        """Embed cases, caching by text."""
        missing = [c.concern for c in cs if c.concern not in cache]
        if missing:
            if prefix:
                vectors = [embedder.embed_query(t) for t in missing]
            else:
                vectors = list(embedder.embed_documents(missing))
            cache.update(zip(missing, vectors, strict=True))
        return np.stack([cache[c.concern] for c in cs])

    return embed


def main() -> None:
    """Run all sensitivity experiments and write the JSON."""
    small = make_embedder("BAAI/bge-small-en-v1.5", True)
    results: dict = {"n_cases": len(cases), "age_features": AGE_FEATURES}

    grid = {}
    for scale in (0.4, 0.8, 1.2, 1.5, 2.0):
        for c in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
            grid[f"C={c},age={scale}"] = run(small, c=c, scale=scale, aug_kinds=("typos", "filler"))
    results["grid"] = grid
    print("grid done", flush=True)

    base = dict(c=8, scale=0.8)
    aug = {
        "no augmentation": run(small, aug_kinds=(), **base),
        "typos only": run(small, aug_kinds=("typos",), **base),
        "chatty only": run(small, aug_kinds=("filler",), **base),
        "typos + chatty (used)": run(small, aug_kinds=("typos", "filler"), **base),
        "typos + chatty, 2 seeds each": run(
            small, aug_kinds=("typos", "filler"), aug_seeds=(1, 2), **base
        ),
    }
    results["augmentation"] = aug
    print("aug done", flush=True)

    results["class_weight"] = {
        "none (used)": run(small, aug_kinds=("typos", "filler"), **base),
        "balanced": run(small, aug_kinds=("typos", "filler"), class_weight="balanced", **base),
    }
    results["age_bands"] = {
        "none (age weight 0)": run(small, aug_kinds=("typos", "filler"), c=8, scale=0.0),
        "child/adult only": run(small, aug_kinds=("typos", "filler"), edges=(18,), **base),
        "5 bands (used)": run(small, aug_kinds=("typos", "filler"), **base),
        "9 bands": run(
            small, aug_kinds=("typos", "filler"), edges=(1, 2, 5, 12, 18, 40, 65, 80), **base
        ),
    }
    print("misc done", flush=True)

    embeddings = {}
    for name, model, prefix in (
        ("bge-small-en-v1.5 (384, used)", "BAAI/bge-small-en-v1.5", True),
        ("bge-base-en-v1.5 (768)", "BAAI/bge-base-en-v1.5", True),
        ("all-MiniLM-L6-v2 (384)", "sentence-transformers/all-MiniLM-L6-v2", False),
    ):
        try:
            embeddings[name] = run(
                make_embedder(model, prefix), aug_kinds=("typos", "filler"), **base
            )
        except Exception as exc:  # model not available offline
            embeddings[name] = {"error": str(exc)[:200]}
        print(name, embeddings[name], flush=True)
    results["embedding_model"] = embeddings
    OUT.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
