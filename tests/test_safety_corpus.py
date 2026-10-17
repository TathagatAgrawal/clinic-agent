"""A corpus of realistic phrases that pins the behaviour of the red-flag rules.

The rules are a conservative starting point that a clinician must review; this corpus makes sure
that reviewed behaviour cannot regress silently.
"""

from __future__ import annotations

import pytest

from clinic_agent.safety.engine import (
    SafetyContext,
    SafetyEngine,
    SafetyResult,
    combine,
    normalize,
)

ENGINE = SafetyEngine()

URGENT = [
    "I have crushing chest pain",
    "pain in my chest spreading to my left arm",
    "my chest feels tight and I am sweating",
    "feels like an elephant is sitting on my chest",
    "I think I'm having a heart attack",
    "I can't breathe",
    "cannot catch my breath",
    "struggling to breathe",
    "he is gasping for air",
    "my child is choking",
    "my baby is turning blue",
    "my face is drooping on one side",
    "slurred speech and weak arm",
    "sudden numbness on my left side",
    "sudden trouble speaking",
    "I want to kill myself",
    "I am thinking of suicide",
    "I don't want to live anymore",
    "I want to end it all",
    "thinking about hurting myself",
    "heavy bleeding that won't stop",
    "I am bleeding a lot",
    "blood is pouring out of the wound",
    "she had a seizure",
    "he passed out and hit the floor",
    "I fainted this morning",
    "he is unresponsive",
    "my throat is swelling after a bee sting",
    "an allergic reaction and my tongue is swollen",
    "anaphylaxis",
    "worst headache of my life",
    "sudden severe headache",
    "I suddenly can't see out of my right eye",
    "lost vision in one eye",
    "I hit my head and now I am confused and vomiting",
    "I am coughing up blood",
    "vomiting blood",
    "my toddler swallowed some pills",
    "I took an overdose",
    "my kid drank bleach",
    "I took too many tablets",
    "I'm pregnant and have severe bleeding",
    "pregnant with severe stomach pain",
    "stiff neck and a high fever",
    "my 2 month old has a fever",
    "my newborn feels hot and is not feeding",
]
REVIEW = [
    "my symptoms are getting much worse",
    "it is spreading very fast",
    "problems after my surgery",
    "after the operation I have a lot of swelling",
    "unbearable pain in my knee",
    "worst pain ever",
    "blood in my urine",
    "black tarry stools",
    "a severe burn on my arm",
    "my 6 month old has a rash",
    "my baby has a fever",
    "I hit my head yesterday",
]
ROUTINE = [
    "dry cough for a week",
    "itchy rash on my arm",
    "knee pain when I climb stairs",
    "I need a repeat prescription",
    "sore throat and runny nose",
    "my toddler has a cold",
    "my 5 year old has a fever",
    "my 30 months old son has a cold",
    "chest congestion and a cough",
    "I get out of breath on the stairs",
    "headache for three days",
    "back pain after gardening",
    "feeling tired",
    "I have a fever and body aches",
    "ear pain for two days",
    "I would like a health check",
    "my stomach hurts after eating",
    "the bleeding from my small cut stopped",
    "",
    "   ",
]


@pytest.mark.parametrize("text", URGENT)
def test_urgent_phrases_escalate(text: str) -> None:
    """Phrases describing emergencies are classified urgent, with guidance to show."""
    result = ENGINE.evaluate(text)
    assert result.disposition == "urgent", (text, result)
    assert result.rule_ids and result.guidance_key


@pytest.mark.parametrize("text", REVIEW)
def test_review_phrases_go_to_a_person(text: str) -> None:
    """Concerning but non-emergency phrases require staff review."""
    assert ENGINE.evaluate(text).disposition == "review", text


@pytest.mark.parametrize("text", ROUTINE)
def test_ordinary_phrases_stay_routine(text: str) -> None:
    """Everyday complaints do not trigger escalation."""
    result = ENGINE.evaluate(text)
    assert result.disposition == "routine" and not result.rule_ids, (text, result)


def test_wording_variations_do_not_evade_the_rules() -> None:
    """Case, punctuation, curly apostrophes, spacing, repeated letters and full-width text."""
    variants = [
        "CHEST   PAIN!!!",
        "chest\npain",
        "I can’t breathe",
        "heeeelp I fainted",
        "ｃｈｅｓｔ ｐａｉｎ",
        "...severe,  uncontrolled   bleeding...",
        "Suicidal thoughts",
    ]
    for text in variants:
        assert ENGINE.evaluate(text).disposition == "urgent", text
    assert normalize("  Hello,   WORLD!! ") == "hello world"


def test_age_context_rules() -> None:
    """Rules that depend on the patient's age apply only to the right ages."""
    infant = SafetyContext(age_years=0.1)
    assert ENGINE.evaluate("she has a fever", infant).disposition == "urgent"
    assert ENGINE.evaluate("she has a fever", SafetyContext(age_years=30)).disposition == "routine"
    assert ENGINE.evaluate("she has a fever").disposition == "routine"  # age unknown: not assumed
    assert ENGINE.evaluate("just a check-up", SafetyContext(age_years=0.8)).disposition == "review"
    assert ENGINE.evaluate("just a check-up", SafetyContext(age_years=2)).disposition == "routine"


def test_known_conservative_behaviours() -> None:
    """Negation and self-corrections are deliberately not interpreted: they still escalate."""
    assert ENGINE.evaluate("I have no chest pain").disposition == "urgent"
    assert ENGINE.evaluate("I fainted, no I just felt dizzy").disposition == "urgent"


def test_results_combine_to_the_most_severe_and_guidance_is_clinic_text() -> None:
    """Combining keeps the worst disposition; guidance includes the clinic's emergency number."""
    review = ENGINE.evaluate("getting much worse")
    urgent = ENGINE.evaluate("crushing chest pain")
    merged = combine(review, urgent, SafetyResult())
    assert merged.disposition == "urgent" and set(merged.rule_ids) >= {"worsening", "cardiac_chest"}
    assert combine().disposition == "routine"
    assert "112" in ENGINE.guidance_text(urgent.guidance_key, "urgent")
    self_harm = ENGINE.evaluate("I want to end my life")
    assert self_harm.guidance_key == "self_harm"
    assert "crisis line" in ENGINE.guidance_text(self_harm.guidance_key, "urgent")
    assert "team" in ENGINE.guidance_text(None, "review")
    rebuilt = ENGINE.result_for_rules(urgent.rule_ids, "urgent")
    assert rebuilt.disposition == "urgent" and rebuilt.guidance_key == urgent.guidance_key
