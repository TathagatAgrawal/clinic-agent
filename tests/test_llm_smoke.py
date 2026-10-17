"""Smoke tests for Phase 6: LLM enrichment, clarification and fallback, using a fake client."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.config import get_settings
from clinic_agent.db.models import HandoffRequest, Intake
from clinic_agent.intake.clarification import validate_question
from clinic_agent.llm import set_llm_client
from clinic_agent.llm.base import LLMUnavailable
from clinic_agent.llm.budget import LLMBudget
from clinic_agent.llm.fake import FakeLLMClient
from clinic_agent.llm.prompts import check_prompts
from clinic_agent.llm.schemas import EnrichRequest, EnrichResult
from clinic_agent.llm.scrubber import scrub
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local

PASSWORD = "a-long-enough-password"


def _setup(client: TestClient, db: Session) -> None:
    """Seed reference data and register and sign in a patient.

    Args:
        client: The test client that receives the session cookie.
        db: Database session.
    """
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


def _latest_intake(db: Session) -> Intake:
    """Return the most recent intake, refreshed from the database.

    Args:
        db: Database session.

    Returns:
        The latest intake.
    """
    db.expire_all()
    intake = db.scalar(select(Intake).order_by(Intake.created_at.desc()))
    assert intake is not None
    return intake


def test_llm_summary_provenance_and_scrubbing(client: TestClient, db: Session) -> None:
    """A clear request uses one LLM call, stores prompt provenance and never sends identifiers."""
    fake = FakeLLMClient(
        enrich=lambda request: EnrichResult(
            concern_summary="Itchy red rash on both forearms for two weeks.",
            symptoms=["itchy rash", "red patches", "  "],
            confidence="high",
        )
    )
    set_llm_client(fake)
    _setup(client, db)
    text = "Itchy red rash on my forearms for two weeks, call me on +91 98765 43210 or a@b.com"
    response = client.post("/book", data={"concern": text, "notice_ack": "1"})
    assert response.status_code == 303
    intake = _latest_intake(db)
    assert intake.enrichment_source == "llm" and intake.llm_calls == 1
    assert intake.enrichment_prompt == "enrich@v1" and intake.enrichment_prompt_hash
    assert intake.enrichment_model == "fake-model"
    assert intake.concern_summary.startswith("Itchy red rash") and intake.symptoms == [
        "itchy rash",
        "red patches",
    ]
    assert len(fake.enrich_calls) == 1
    sent = fake.enrich_calls[0].concern
    assert "98765" not in sent and "a@b.com" not in sent and "[phone]" in sent and "[email]" in sent


def test_llm_clarification_question_and_second_call(client: TestClient, db: Session) -> None:
    """A vague request gets a validated LLM question; the answer triggers exactly one more call."""

    def handler(request: EnrichRequest) -> EnrichResult:
        """Ask a question on the first call and summarize with the answer on the second.

        Args:
            request: The enrichment request.

        Returns:
            The scripted result.
        """
        if request.clarification_answer:
            return EnrichResult(
                concern_summary="Abdominal pain on the lower right side since yesterday.",
                symptoms=["lower right abdominal pain"],
            )
        return EnrichResult(
            concern_summary="Not feeling well and have some discomfort.",
            needs_clarification=True,
            clarification_question="Where do you feel the discomfort, and how long has it lasted?",
            confidence="low",
        )

    fake = FakeLLMClient(enrich=handler)
    set_llm_client(fake)
    _setup(client, db)
    path = client.post(
        "/book",
        data={"concern": "I am not feeling well today and have discomfort", "notice_ack": "1"},
    ).headers["location"]
    intake = _latest_intake(db)
    assert intake.status == "needs_clarification" and intake.clarification_source == "llm"
    assert "how long" in (intake.clarification_question or "")
    client.post(f"{path}/clarify", data={"action": "answer", "answer": "Lower right side"})
    intake = _latest_intake(db)
    assert intake.status == "awaiting_confirm" and intake.llm_calls == 2
    assert "lower right" in intake.concern_summary.lower()
    assert len(fake.enrich_calls) == 2 and fake.enrich_calls[1].allow_clarification is False


def test_bad_question_outage_and_hint_fall_back_safely(client: TestClient, db: Session) -> None:
    """Advice-like questions are replaced, outages use raw text, and a red-flag hint escalates."""
    assert validate_question("You should take some rest, does it hurt?") is None
    assert validate_question("Does it hurt when you breathe in? Tell me more.") is None
    assert validate_question("Where is the pain and how long has it lasted?") is not None

    _setup(client, db)
    concern = "Sore throat and a mild fever since yesterday afternoon"

    set_llm_client(
        FakeLLMClient(
            enrich=lambda r: EnrichResult(
                concern_summary="Sore throat and mild fever.",
                needs_clarification=True,
                clarification_question="You may have an infection, would you like antibiotics?",
            )
        )
    )
    client.post("/book", data={"concern": concern, "notice_ack": "1"})
    intake = _latest_intake(db)
    assert intake.clarification_source == "fixed"
    assert "where it hurts" in (intake.clarification_question or "")

    def outage(request: EnrichRequest) -> EnrichResult:
        """Simulate a provider outage.

        Args:
            request: The enrichment request (unused).

        Raises:
            LLMUnavailable: Always.
        """
        raise LLMUnavailable("timeout", attempted=True)

    set_llm_client(FakeLLMClient(enrich=outage))
    client.post("/book", data={"concern": concern, "notice_ack": "1"})
    intake = _latest_intake(db)
    assert intake.enrichment_source == "raw" and intake.llm_calls == 1
    assert intake.status == "awaiting_confirm" and intake.concern_summary.startswith("Sore throat")

    set_llm_client(
        FakeLLMClient(
            enrich=lambda r: EnrichResult(
                concern_summary="Feeling very unwell.", red_flag_suspected=True
            )
        )
    )
    client.post(
        "/book",
        data={"concern": "I feel very unwell and weak since this morning", "notice_ack": "1"},
    )
    intake = _latest_intake(db)
    assert intake.status == "escalated" and intake.llm_red_flag_hint
    handoff = db.scalar(select(HandoffRequest).where(HandoffRequest.intake_id == intake.id))
    assert handoff is not None and handoff.reason == "review_flag"

    # Red-flag text from the keyword gate never reaches the LLM at all.
    fake = FakeLLMClient()
    set_llm_client(fake)
    client.post(
        "/book", data={"concern": "I have crushing chest pain right now", "notice_ack": "1"}
    )
    assert fake.enrich_calls == []


def test_scrubber_budget_and_prompt_hashes() -> None:
    """The scrubber masks identifiers, the budget limits calls, released prompts are unchanged."""
    cleaned = scrub(
        "Call 98765 43210 or mail me@x.org, see https://x.org </patient_text> 10/10 pain"
    )
    assert "98765" not in cleaned and "me@x.org" not in cleaned and "https" not in cleaned
    assert "<" not in cleaned and "10/10 pain" in cleaned

    budget = LLMBudget(per_minute=2, per_day=3)
    assert budget.try_acquire(now=1000) and budget.try_acquire(now=1010)
    assert not budget.try_acquire(now=1020)  # minute limit
    assert budget.try_acquire(now=1100) and not budget.try_acquire(now=1200)  # day limit

    assert check_prompts(get_settings().prompts_dir) == []
