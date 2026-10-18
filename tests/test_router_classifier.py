"""Tests for the trained specialty router: artifact handling, decisions, dataset and integration."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.config import REPO_ROOT, get_routing_policy, get_settings
from clinic_agent.db.models import RoutingDecision
from clinic_agent.evaluation.cases import RoutingCase, load_split, primary_label
from clinic_agent.matching.classifier import (
    RouterArtifactError,
    RouterModel,
    age_features,
    apply_calibration,
    choose_specialties_classifier,
    get_router_model,
    score_specialties_classifier,
)
from clinic_agent.matching.index import SpecialtyEntry
from clinic_agent.matching.service import MatchingService
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local
from clinic_agent.training import train as train_module
from clinic_agent.training.dataset import CLASSES, load_all, validate
from tests.helpers import CsrfClient

PASSWORD = "a-long-enough-password"


def _entry(code: str, *, default: bool = False, min_age: int = 0, max_age: int = 120):
    """Build a vector-less specialty entry.

    Args:
        code: Specialty code.
        default: Whether it is the default specialty.
        min_age: Lowest eligible age.
        max_age: Highest eligible age.

    Returns:
        The entry.
    """
    return SpecialtyEntry(
        id=uuid.uuid4(),
        code=code,
        name=code,
        description="",
        min_age=min_age,
        max_age=max_age,
        preferred_min_age=None,
        preferred_max_age=None,
        is_default=default,
        exemplars=np.zeros((0, 0), dtype=np.float32),
    )


ENTRIES = [
    _entry("general_medicine", default=True),
    _entry("pediatrics", max_age=17),
    _entry("dermatology"),
    _entry("ent"),
]


def _decide(probs: dict[str, float], age: float = 40, p_min: float = 0.7):
    """Run the classifier decision rule on class probabilities.

    Args:
        probs: Probability per class (``out_of_scope`` included).
        age: Patient age.
        p_min: Probability threshold.

    Returns:
        The decision.
    """
    scores = score_specialties_classifier(probs, ENTRIES, age)
    return choose_specialties_classifier(
        scores, probs.get("out_of_scope", 0.0), p_min=p_min, delta_include=0.05
    )


def test_confident_specialist_is_matched_and_low_confidence_falls_back() -> None:
    """A specialist needs the top probability and at least p_min; otherwise General Medicine."""
    base = {"general_medicine": 0.1, "pediatrics": 0.0, "ent": 0.0, "out_of_scope": 0.0}
    matched = _decide({**base, "dermatology": 0.85, "general_medicine": 0.15})
    assert matched.outcome == "matched" and matched.selected[0].entry.code == "dermatology"
    unsure = _decide({**base, "dermatology": 0.5, "general_medicine": 0.3, "out_of_scope": 0.2})
    assert unsure.outcome == "default_specialty"
    assert unsure.reason_codes == ["LOW_CONFIDENCE_DEFAULT"]
    generalist = _decide({**base, "dermatology": 0.2, "general_medicine": 0.8})
    assert generalist.reason_codes == ["GENERALIST_PREFERRED"]


def test_out_of_scope_goes_to_general_medicine() -> None:
    """When out_of_scope is the most probable class the default specialty is chosen."""
    decision = _decide({"general_medicine": 0.1, "dermatology": 0.3, "out_of_scope": 0.6})
    assert decision.selected[0].entry.code == "general_medicine"
    assert decision.reason_codes == ["OUT_OF_SCOPE"]
    # Even a high specialist probability does not win against a larger out_of_scope probability.
    close = _decide({"general_medicine": 0.0, "dermatology": 0.74, "out_of_scope": 0.76}, p_min=0.7)
    assert close.outcome == "default_specialty"


def test_age_eligibility_is_a_hard_filter() -> None:
    """An adult is never routed to pediatrics, however probable the model finds it."""
    probs = {"general_medicine": 0.05, "pediatrics": 0.95, "dermatology": 0.0, "ent": 0.0}
    adult = _decide(probs, age=30)
    assert adult.outcome == "default_specialty"
    child = _decide(probs, age=6)
    assert child.outcome == "matched" and child.selected[0].entry.code == "pediatrics"


def test_second_specialist_included_only_when_close() -> None:
    """A runner-up within delta_include of the best specialist is offered as a second option."""
    decision = _decide(
        {"general_medicine": 0.02, "dermatology": 0.5, "ent": 0.47, "pediatrics": 0}, p_min=0.4
    )
    assert [s.entry.code for s in decision.selected] == ["dermatology", "ent"]
    far = _decide({"general_medicine": 0.02, "dermatology": 0.8, "ent": 0.15, "pediatrics": 0})
    assert [s.entry.code for s in far.selected] == ["dermatology"]


def test_age_bands_and_calibration_functions() -> None:
    """Age bands are one-hot at the documented edges; calibrations return normalized rows."""
    bands = {0: 0, 1: 0, 2: 1, 11: 1, 12: 2, 17: 2, 18: 3, 64: 3, 65: 4, 99: 4}
    for age, band in bands.items():
        assert int(np.argmax(age_features(age, 1.0))) == band
    logits = np.array([[2.0, 0.0, -1.0], [0.1, 0.0, 0.2]])
    for calibration in (
        {"kind": "none"},
        {"kind": "temperature", "temperature": 2.0},
        {"kind": "isotonic", "x": [[0, 1]] * 3, "y": [[0, 1]] * 3},
    ):
        probs = apply_calibration(logits, calibration)
        assert np.allclose(probs.sum(axis=1), 1.0)
    assert apply_calibration(logits, {"kind": "temperature", "temperature": 5.0}).max() < (
        apply_calibration(logits, {"kind": "none"}).max()
    )
    with pytest.raises(RouterArtifactError):
        apply_calibration(logits, {"kind": "magic"})


def _model(embedding_model: str = "test-model") -> RouterModel:
    """Build a tiny valid router model.

    Args:
        embedding_model: Embedding model recorded in the metadata.

    Returns:
        The model.
    """
    classes = ["general_medicine", "dermatology", "out_of_scope"]
    return RouterModel(
        classes=classes,
        coef=np.zeros((3, 4), dtype=np.float32),
        intercept=np.zeros(3, dtype=np.float32),
        age_scale=1.0,
        calibration={"kind": "none"},
        metadata={"embedding_model": embedding_model},
    )


def test_artifact_roundtrip_and_incompatibility_detection(tmp_path: Path) -> None:
    """A saved artifact loads identically; wrong model, classes or missing files are refused."""
    base = tmp_path / "router.v9"  # a dot in the name must not be mistaken for an extension
    _model().save(base)
    assert (tmp_path / "router.v9.npz").exists() and (tmp_path / "router.v9.json").exists()
    loaded = RouterModel.load(base)
    assert loaded.classes == _model().classes and loaded.coef.shape == (3, 4)
    loaded.check_compatible("test-model", {"general_medicine", "dermatology"})
    with pytest.raises(RouterArtifactError):
        loaded.check_compatible("other-model", {"general_medicine"})
    with pytest.raises(RouterArtifactError):
        loaded.check_compatible("test-model", {"general_medicine", "ent"})
    with pytest.raises(RouterArtifactError):
        RouterModel.load(tmp_path / "missing")
    document = json.loads((tmp_path / "router.v9.json").read_text())
    document["classes"] = ["only", "two"]
    (tmp_path / "router.v9.json").write_text(json.dumps(document))
    with pytest.raises(RouterArtifactError):
        RouterModel.load(base)


def test_get_router_model_returns_none_when_unusable(tmp_path: Path) -> None:
    """The runtime loader degrades to None (the similarity router) instead of raising."""
    assert get_router_model("no/such/artifact", "m", {"general_medicine"}, tmp_path) is None
    _model("a-model").save(tmp_path / "ok")
    assert get_router_model("ok", "different", {"general_medicine"}, tmp_path) is None
    assert get_router_model("ok", "a-model", {"general_medicine"}, tmp_path) is not None


def test_committed_artifacts_are_compatible_with_the_configuration() -> None:
    """Every released artifact loads; the default policy's artifact matches the configuration."""
    policy = get_routing_policy()
    codes = {"general_medicine", "ent"}
    for name, embedding in (
        ("routing_classifier.v1", "BAAI/bge-small-en-v1.5"),
        ("routing_classifier.v2", "BAAI/bge-small-en-v1.5"),
        ("routing_classifier.v3", "BAAI/bge-base-en-v1.5"),
    ):
        model = RouterModel.load(REPO_ROOT / "models" / name)
        assert model.classes == list(CLASSES)
        model.check_compatible(embedding, codes)
        with pytest.raises(RouterArtifactError):
            model.check_compatible("some/other-model", codes)
    assert policy.router.kind == "classifier"
    active = RouterModel.load(REPO_ROOT / policy.router.artifact)
    active.check_compatible(get_settings().embedding_model, codes)
    # The policy's threshold is the one chosen by cross-validation and recorded in the artifact.
    assert policy.router.p_min == active.metadata["recommended_policy"]["p_min"]
    assert policy.router.delta_include == active.metadata["recommended_policy"]["delta_include"]


def test_dataset_is_valid_and_isolated() -> None:
    """Labels, ids and families are consistent; no family spans splits; sizes are as planned."""
    splits = load_all()
    report = validate(splits)
    assert report.problems == []
    assert len(splits["train"]) >= 1100 and len(splits["val"]) >= 300
    assert len(splits["test"]) >= 200 and len(splits["heldout"]) >= 200
    for split_cases in splits.values():
        assert {primary_label(c) for c in split_cases} == set(CLASSES)
    # Every unsupported (out_of_scope) case resolves to the default specialty first.
    for case in load_split("train"):
        if primary_label(case) == "out_of_scope":
            assert case.acceptable[0] == "general_medicine"
            assert "out_of_scope" not in case.acceptable


def test_training_is_reproducible_with_a_fixed_seed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Two runs with the same seed produce identical weights (small grid and a fake embedder)."""

    class HashEmbedder:
        """Deterministic bag-of-words embedder: enough signal to fit, no model download."""

        model_name = "hash-embedder"

        def embed_query(self, text: str) -> np.ndarray:
            """Embed one text by hashing its words into 64 buckets.

            Args:
                text: The text.

            Returns:
                A unit-length vector.
            """
            vector = np.zeros(64, dtype=np.float32)
            for word in text.lower().split():
                vector[sum(map(ord, word)) % 64] += 1.0
            norm = np.linalg.norm(vector)
            return vector / norm if norm else vector

        def embed_documents(self, texts: list[str]) -> np.ndarray:
            """Embed several texts.

            Args:
                texts: The texts.

            Returns:
                An ``(n, 64)`` array.
            """
            return np.stack([self.embed_query(t) for t in texts])

    monkeypatch.setattr(train_module, "C_GRID", (4.0,))
    monkeypatch.setattr(train_module, "AGE_SCALE_GRID", (0.8,))
    first = train_module.train_router(tmp_path / "a", embedder=HashEmbedder(), log=lambda _: None)
    second = train_module.train_router(tmp_path / "b", embedder=HashEmbedder(), log=lambda _: None)
    assert np.array_equal(first.coef, second.coef)
    assert first.metadata["recommended_policy"] == second.metadata["recommended_policy"]
    assert RouterModel.load(tmp_path / "a").classes == list(CLASSES)


def test_service_falls_back_when_the_artifact_is_unusable(db: Session) -> None:
    """With a missing artifact the classifier path returns None so matching uses similarity."""
    seed_all(db, today=today_local(), demo_users=False)
    db.flush()
    policy = get_routing_policy().model_copy(
        update={"router": get_routing_policy().router.model_copy(update={"kind": "classifier"})}
    )
    broken = policy.model_copy(
        update={"router": policy.router.model_copy(update={"artifact": "models/does_not_exist"})}
    )
    assert MatchingService(policy=broken)._classify_specialty(db, "itchy rash", 30) is None
    working = MatchingService(policy=policy)._classify_specialty(db, "itchy rash on my arms", 30)
    assert working is not None
    scores, decision, out_of_scope = working
    assert 0.0 <= out_of_scope <= 1.0 and len(scores) == 5
    assert decision.selected[0].entry.code in {"dermatology", "general_medicine"}


def test_routing_decision_records_probabilities_without_symptom_text(
    client: CsrfClient, db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With policy v5 the stored decision has class probabilities and none of the patient text."""
    monkeypatch.setenv("ROUTING_POLICY_FILE", "routing_policy.v5.yaml")
    get_settings.cache_clear()
    get_routing_policy.cache_clear()
    try:
        seed_all(db, today=today_local(), demo_users=False)
        db.commit()
        client.post(
            "/register",
            data={
                "email": "pat@example.com",
                "password": PASSWORD,
                "full_name": "Pat Patient",
                "date_of_birth": "1990-04-02",
                "phone": "+91 98765 43210",
            },
        )
        concern = "my toothache zebra123 is severe and my gum is swollen"
        path = client.post("/book", data={"concern": concern, "notice_ack": "1"}).headers[
            "location"
        ]
        client.post(
            f"{path}/confirm", data={"concern_summary": concern, "symptoms": "", "doctor_id": ""}
        )
        decision = db.scalar(select(RoutingDecision))
        assert decision is not None and decision.policy_version == "routing.v5"
        assert "out_of_scope" in decision.specialty_scores
        assert decision.outcome == "default_specialty"
        assert "OUT_OF_SCOPE" in decision.reason_codes
        stored = json.dumps(
            [decision.specialty_scores, decision.reason_codes, decision.doctor_scores]
        )
        assert "zebra123" not in stored and "toothache" not in stored
    finally:
        get_settings.cache_clear()
        get_routing_policy.cache_clear()


def test_original_cases_still_resolve_labels() -> None:
    """Hand-written cases without a label get one derived from their tags and acceptable list."""
    cases = {c.id: c for c in load_split("test")}
    assert isinstance(cases["hd-11"], RoutingCase)
    assert primary_label(cases["hd-11"]) == "out_of_scope"
    assert primary_label(cases["de-01"]) == "dermatology"
    assert primary_label(cases["pe-03"]) == "pediatrics"
