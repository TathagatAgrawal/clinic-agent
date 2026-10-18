"""Label-free study of how the embedding model affects the doctor ranking.

Run from the repository root: ``uv run python docs/reports/doctor_ranking_study.py``.
It ranks the seeded doctors for every dataset case (all four splits) under the original
configuration (bge-small embedding, similarity router with the v2 thresholds) and the current one
(bge-base embedding, classifier router), holding availability, workload and language neutral so
that only the embedding-dependent components (``spec`` and ``focus``) can decide. Output:
``docs/reports/router_doctor_ranking_study.json``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import yaml

from clinic_agent.config import REPO_ROOT, DoctorWeights, get_settings
from clinic_agent.db.models import Doctor
from clinic_agent.evaluation.cases import RoutingCase, load_split, primary_label
from clinic_agent.evaluation.router_eval import (
    load_policy,
    similarity_entries,
    similarity_scores,
)
from clinic_agent.matching.classifier import (
    RouterModel,
    choose_specialties_classifier,
    score_specialties_classifier,
)
from clinic_agent.matching.embeddings import FastEmbedder
from clinic_agent.matching.ranker import DoctorCandidate, rank_doctors
from clinic_agent.matching.specialty import choose_specialties
from clinic_agent.training.metrics import entries_from_config

OUT = REPO_ROOT / "docs" / "reports" / "router_doctor_ranking_study.json"
SMALL, BASE = "BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"
WEIGHTS = DoctorWeights(spec=0.35, focus=0.25, early=0.25, load=0.10, lang=0.05)
NOW = datetime(2026, 10, 19, 9, 0, tzinfo=UTC)
# A weak, self-made proxy for "which general-medicine doctor's focus fits": keywords taken from
# the two doctors' focus texts. Cases matching only one list get a proxy label.
RAO_WORDS = ("cough", "cold", "fever", "flu", "blood pressure", "bp ", "diabet", "sugar", "tired",
             "fatigue", "exhaust", "energy", "thyroid", "temperature", "chills", "sore throat")  # fmt: skip
MEHTA_WORDS = ("stomach", "tummy", "digest", "nausea", "vomit", "diarrh", "constipat", "reflux",
               "heartburn", "headache", "bloat", "check-up", "check up", "health check", "cut ",
               "burn", "cramp", "bowel", "indigestion", "piles")  # fmt: skip


def proxy_label(text: str) -> str | None:
    """Keyword proxy for the better-fitting general medicine doctor.

    Args:
        text: The concern text.

    Returns:
        ``rao``, ``mehta`` or None when neither or both keyword lists match.
    """
    t = text.lower() + " "
    rao = any(w in t for w in RAO_WORDS)
    mehta = any(w in t for w in MEHTA_WORDS)
    if rao == mehta:
        return None
    return "rao" if rao else "mehta"


def kendall_tau_two(a: list[str], b: list[str]) -> float:
    """Agreement of two rankings of the same items (1 = identical order).

    Args:
        a: First ranking.
        b: Second ranking.

    Returns:
        Kendall's tau.
    """
    n = len(a)
    if n < 2:
        return 1.0
    pos = {x: i for i, x in enumerate(b)}
    concordant = sum(1 for i in range(n) for j in range(i + 1, n) if pos[a[i]] < pos[a[j]])
    pairs = n * (n - 1) / 2
    return (2 * concordant - pairs) / pairs


def main() -> None:
    """Run the study."""
    settings = get_settings()
    specialties = yaml.safe_load((settings.config_dir / "specialties.yaml").read_text())[
        "specialties"
    ]
    doctor_rows = yaml.safe_load((settings.config_dir / "doctors.seed.yaml").read_text())["doctors"]
    names = [d["display_name"] for d in doctor_rows]
    cases: list[RoutingCase] = []
    for split in ("train", "val", "test", "heldout"):
        cases += load_split(split)
    result: dict = {"n_cases": len(cases), "doctors": names}

    embedders = {"small": FastEmbedder(SMALL), "base": FastEmbedder(BASE)}
    cos: dict[str, np.ndarray] = {}
    for key, emb in embedders.items():
        focus = np.asarray(emb.embed_documents([d["focus_text"] for d in doctor_rows]))
        queries = np.stack([emb.embed_query(c.concern) for c in cases])
        cos[key] = queries @ focus.T  # (cases, doctors)

    # --- A. general medicine doctors: how decisive and how stable is the focus component?
    gm = [i for i, c in enumerate(cases) if primary_label(c) == "general_medicine"]
    rao = names.index("Dr. Anita Rao")
    mehta = names.index("Dr. Rahul Mehta")
    block: dict = {"cases": len(gm)}
    for key in cos:
        diff = cos[key][gm, rao] - cos[key][gm, mehta]
        block[key] = {
            "median_abs_cosine_gap": round(float(np.median(np.abs(diff))), 4),
            "share_gap_below_0.01": round(float((np.abs(diff) < 0.01).mean()), 3),
            "share_gap_below_0.02": round(float((np.abs(diff) < 0.02).mean()), 3),
            "share_rao_first": round(float((diff > 0).mean()), 3),
        }
    win_small = cos["small"][gm, rao] > cos["small"][gm, mehta]
    win_base = cos["base"][gm, rao] > cos["base"][gm, mehta]
    block["top1_agreement_small_vs_base"] = round(float((win_small == win_base).mean()), 3)
    proxies = [(i, proxy_label(cases[i].concern)) for i in gm]
    proxies = [(i, p) for i, p in proxies if p]
    block["proxy_labeled_cases"] = len(proxies)
    for key in cos:
        hit = [(cos[key][i, rao] > cos[key][i, mehta]) == (p == "rao") for i, p in proxies]
        block[key]["proxy_top1_accuracy"] = round(float(np.mean(hit)), 3)
    # With two candidates the rescaled focus is 0 or 1 whatever the gap: 0.25 weight swings.
    result["general_medicine_pair"] = block

    # --- B. router decisions and the pool that reaches the ranking
    small_entries = similarity_entries(specialties, embedders["small"])
    base_entries = similarity_entries(specialties, embedders["base"])
    v2 = load_policy("routing_policy.v2.yaml")
    v5 = load_policy("routing_policy.v5.yaml")
    sim_small_scores = similarity_scores(cases, small_entries, embedders["small"], v2.specialty)
    sim_base_scores = similarity_scores(cases, base_entries, embedders["base"], v5.specialty)
    clf = RouterModel.load(REPO_ROOT / "models" / "routing_classifier.v3")
    config_entries = entries_from_config(specialties)
    configs: dict[str, list[list[str]]] = {}
    configs["old: similarity, bge-small, v2 thresholds"] = [
        [s.entry.code for s in choose_specialties(sc, v2.specialty).selected]
        for sc in sim_small_scores
    ]
    configs["similarity, bge-base, re-tuned"] = [
        [s.entry.code for s in choose_specialties(sc, v5.specialty).selected]
        for sc in sim_base_scores
    ]
    clf_selected = []
    for case, query in zip(
        cases, np.stack([embedders["base"].embed_query(c.concern) for c in cases]), strict=True
    ):
        probs = clf.probabilities(query, case.age)
        scores = score_specialties_classifier(probs, config_entries, case.age)
        decision = choose_specialties_classifier(
            scores,
            probs["out_of_scope"],
            p_min=v5.router.p_min,
            delta_include=v5.router.delta_include,
        )
        clf_selected.append(([s.entry.code for s in decision.selected], probs))
    configs["current: classifier, bge-base"] = [sel for sel, _ in clf_selected]
    pool_stats = {}
    for name, selected in configs.items():
        pool_stats[name] = {
            "general_medicine_pool_2_doctors": sum(s == ["general_medicine"] for s in selected),
            "single_specialist_1_doctor": sum(
                len(s) == 1 and s != ["general_medicine"] for s in selected
            ),
            "two_specialists_2_doctors": sum(len(s) == 2 for s in selected),
        }
    result["decisions_reaching_the_ranking"] = pool_stats

    # --- C. two-specialist cases: ranking by spec + focus (availability neutral)
    code_to_doctor = {
        d["specialties"][0]: i
        for i, d in enumerate(doctor_rows)
        if d["specialties"][0] != "general_medicine"
    }
    gm_doctors = [i for i, d in enumerate(doctor_rows) if "general_medicine" in d["specialties"]]
    doctors = [
        Doctor(display_name=d["display_name"], languages=d["languages"]) for d in doctor_rows
    ]

    def rank(
        case_idx: int, selected: list[str], spec_scores: dict[str, float], focus_key: str
    ) -> list[str]:
        """Rank the pool of the selected specialties with neutral availability."""
        pool = []
        for code in selected:
            ids = gm_doctors if code == "general_medicine" else [code_to_doctor[code]]
            for i in ids:
                pool.append(
                    DoctorCandidate(
                        doctor=doctors[i],
                        spec_score=spec_scores.get(code, 0.0),
                        focus_cosine=float(cos[focus_key][case_idx, i]),
                        first_slot=NOW,
                        booked_minutes=0.0,
                    )
                )
        ranked = rank_doctors(pool, WEIGHTS, NOW, 336.0, None)
        return [s.candidate.doctor.display_name for s in ranked]

    two = [i for i, (sel, _) in enumerate(clf_selected) if len(sel) == 2]
    block = {"cases": len(two)}
    first_is_top_specialty = 0
    for i in two:
        sel, probs = clf_selected[i]
        order = rank(i, sel, probs, "base")
        first_is_top_specialty += order[0] == doctors[code_to_doctor[sel[0]]].display_name
    block["classifier_bge_base_top_doctor_is_top_specialty_doctor"] = (
        round(first_is_top_specialty / len(two), 3) if two else None
    )
    two_sim = [
        i
        for i, sel in enumerate(configs["old: similarity, bge-small, v2 thresholds"])
        if len(sel) == 2
    ]
    agree = 0
    for i in two_sim:
        sel = configs["old: similarity, bge-small, v2 thresholds"][i]
        spec = {s.entry.code: s.boosted for s in sim_small_scores[i]}
        order = rank(i, sel, spec, "small")
        agree += order[0] == doctors[code_to_doctor[sel[0]]].display_name
    block["old_similarity_bge_small_cases"] = len(two_sim)
    block["old_similarity_bge_small_top_doctor_is_top_specialty_doctor"] = (
        round(agree / len(two_sim), 3) if two_sim else None
    )
    result["two_specialist_pool"] = block

    # --- D. top doctor under old and current configuration (neutral availability)
    same = total = 0
    for i, case in enumerate(cases):
        old_sel = configs["old: similarity, bge-small, v2 thresholds"][i]
        new_sel, probs = clf_selected[i]
        spec_old = {s.entry.code: s.boosted for s in sim_small_scores[i]}
        top_old = rank(i, old_sel, spec_old, "small")[0]
        top_new = rank(i, new_sel, probs, "base")[0]
        total += 1
        same += top_old == top_new
    result["top_doctor_old_vs_current_config"] = {
        "same_top_doctor_share": round(same / total, 3),
        "note": "differences come from the router and from the embedding together",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
