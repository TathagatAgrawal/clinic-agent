# v1 Implementation Task List

Companion to the [HLD](2026-10-17-clinic-agent-hld.md) and [LLD](2026-10-17-clinic-agent-lld.md). Section references (for example "LLD §6.2") point at the LLD.

## Working rules

- Happy path first. Each phase ends with something runnable end to end; edge cases, security hardening and the full test plan come in the final phase.
- Testing during development is limited to one smoke test per milestone phase (marked "smoke") so regressions in the main flow are caught. The test plan in LLD §16 is executed in Phase 9.
- The system must work with the LLM off from Phase 5 onward; the LLM is added in Phase 6.
- Python rules: module docstring in every `.py` file and a Google-style docstring on every function, method and test (ruff enforces it).
- Commits: one per phase (or finer), single-line messages, no attribution lines, and only when asked.

## Prerequisites

- PostgreSQL 16 installed locally (`brew install postgresql@16`), with databases `clinic_agent` and `clinic_agent_test`.
- Optional: a Gemini API key in `.env` (needed from Phase 6; earlier phases do not need it).
- Confirmed or accepted placeholders: clinic time zone, emergency number (LLD §4).

## Phase 0: Foundations

- [x] Add dependencies with uv (LLD §3), plus a `[project.scripts]` entry for the `clinic-agent` CLI.
- [x] Create the `src/clinic_agent/` package skeleton and the `config/` directory.
- [x] `.env.example`; `.env` stays git-ignored (local PostgreSQL replaces Docker Compose).
- [x] `config.py`: `Settings` (pydantic-settings) and typed loaders for the YAML policy files (`clinic.yaml`, `routing_policy.v1.yaml`, `copy.yaml`).
- [x] structlog setup with a request-id middleware and JSON/console renderers; route uvicorn and SQLAlchemy logs through it.
- [x] `db/` engine, session dependency (one transaction per request), declarative base.
- [x] SQLAlchemy models for all tables in LLD §5.
- [x] Alembic baseline migration: extensions (`btree_gist`, `citext`, `pgcrypto`), tables, check constraints, the two exclusion constraints, and the append-only trigger on `audit_event`.
- [x] `main.py` app factory with `/healthz`; run the app and apply migrations against the local PostgreSQL.

## Phase 1: Auth and base UI

- [x] Password hashing (Argon2id), session creation/lookup (hashed token, cookie), logout.
- [x] Register (patients), login, logout routes and templates.
- [x] RBAC dependencies: `require_patient`, `require_staff`, `require_admin`; an `Actor` object passed to services.
- [x] Base Jinja2 layout (mobile-first), vendored HTMX, role-aware nav.
- [x] Audit service (`AuditService.record`) and the audit action names used so far.
- [x] CLI: `create-user --role staff|admin`.
- [x] Smoke: register, log in and reach a role-gated page.

## Phase 2: Scheduling and booking core

- [x] YAML content: `specialties.yaml` (with exemplar phrases), `doctors.seed.yaml` (synthetic doctors, focus text, hours, one leave block).
- [x] CLI `seed`: upsert appointment types, specialties, doctors, availability rules and exceptions (embeddings come in Phase 5).
- [x] Scheduling: clinic-zone date expansion with DST handling, exception and booking subtraction, grid alignment, `find_slots` and `is_bookable` (LLD §6.1).
- [x] Booking service: `book`, `cancel`, `reschedule`, `set_status`, with doctor-row lock, revalidation, policy checks, idempotency, audit event and outbox row in the same transaction (LLD §6.2 to 6.4).
- [x] Notification outbox service (`enqueue`).
- [x] CLI `add-leave` (prints conflicting appointments).
- [x] Smoke: seed, find slots, book, cancel, reschedule in a test using the service layer.

## Phase 3: Patient portal and staff dashboard

- [x] Patient: `/appointments` list (upcoming, past, cancelled, rescheduled), detail with policy text, cancel with confirmation, reschedule (offers for the same doctor and type, then confirm).
- [x] Patient: `/notices` page and the unread badge in the header; the confirmation screen note about no email/SMS reminders.
- [x] Staff: `/staff` dashboard (today, counts by status, upcoming, open handoffs placeholder).
- [x] Staff: `/staff/schedule` day/list view with filters (date, doctor, status, specialty, follow-up).
- [x] Staff: appointment detail (contact, links, audit history) and actions: cancel, reschedule, status/check-in, each with a reason field.
- [x] Staff: create appointment for a patient (patient search, doctor, type, slot picker).
- [x] Smoke: staff books for a patient; the patient sees it and cancels it.

## Phase 4: Safety and intake without the LLM

- [x] Safety engine and `red_flags.v1.yaml` (normalization, rules, contextual age rules, guidance templates) (LLD §8).
- [x] Intake schemas and `IntakeForm` validation; the form page with the AI notice acknowledgement.
- [x] Intake service: submit (safety first, raw-text enrichment, deterministic vague-text clarification), answer or skip clarification, confirm summary (re-run safety), status machine and superseding of older intakes (LLD §9.6 to 9.9).
- [x] Summary editor page, clarification page, "Talk to a receptionist" action.
- [x] Handoff requests: creation from escalations and patient requests; staff queue page (list, assign, update, resolve).
- [x] `copy.yaml` with the fixed clarification question and messages.
- [x] Smoke: submit the form, reach the confirmed summary; a red-flag text escalates and creates a handoff.

## Phase 5: Matching and the end-to-end happy path

- [x] Local embedding model wrapper (`fastembed`, bge-small) and `EmbeddingIndex` (compute on `seed`, load into NumPy at startup, hash-based recompute).
- [x] Specialty scoring, confidence gating and General Medicine fallback (LLD §10.2 steps 1 to 4).
- [x] Doctor scoring and overrides (requested doctor) (steps 5 and 6).
- [x] Slot candidates and diverse top-3 offer selection; reason codes and reason text (steps 7 to 9).
- [x] Persist `routing_decision` and `slot_offer`; offers page, offer review with policy, book from offer (offer id as idempotency basis), "more times" and slot-taken fallback to fresh offers.
- [x] Booking confirmation screen and the link into the patient's appointment list.
- [x] Smoke: the full patient flow from form to a confirmed booking with the LLM disabled.

## Phase 6: LLM enrichment and clarification

- [x] `LLMClient` protocol, `FakeLLMClient`, `GeminiClient` (structured output, timeout, one retry), `LLMBudget`, and the scrubber.
- [x] Prompt registry (`prompts/enrich/v1.yaml`, `prompts/rerank/v1.yaml`, `config/prompts.yaml`, `HASHES.txt`, `prompts-check` CLI) (LLD §9.4).
- [x] `enrich_or_raw`: LLM call with fallback to the raw-text path; store prompt name, hash and model on the intake.
- [x] Clarification: LLM-proposed question with `validate_question` and the fixed-question fallback; the second (re-extraction) call after an answer; two-call cap; red-flag hint merged as escalate-only.
- [x] Use enrichment output (summary and symptoms) in the matching query.
- [x] Smoke: the flow works with the fake LLM, and with a real Gemini key a live run completes.

## Phase 7: Follow-ups

- [x] "Book follow-up" action on completed appointments; parent ownership and 90-day window checks.
- [x] Follow-up form mode (what has changed, previous doctor preselected) and the follow-up appointment type.
- [x] Previous-doctor-first ranking; alternatives and handoff (`followup_no_slots`) when they have no slots.
- [x] Parent/child links shown in the patient and staff appointment views.
- [x] Smoke: complete an appointment as staff, then book a linked follow-up as the patient.

## Phase 8: Evaluation harnesses

- [x] `eval/routing_cases.yaml` (initial cases, clearly marked as needing clinician review) and `eval-routing` (top-1, top-2, fallback rate, wrong-specialist rate, confusion table).
- [x] `eval/enrichment_cases.yaml` and `eval-prompts` with the response cache, throttling and committed reports (LLD §10.7).
- [x] Baseline reports: raw-text routing and `enrich@v1`; tune the thresholds if the baseline is poor.
- [x] Optional re-rank stage behind `rerank.enabled` (off), plus `eval-routing --rerank`.

## Phase 9: Edge-case testing and hardening

- [x] Implement the test plan in LLD §16: slot generation and DST property tests, booking concurrency, reschedule atomicity, policy boundaries, route-by-role authorization matrix and cross-patient access, safety corpus, LLM boundary with hostile outputs, zero-LLM path and call cap, intake status transitions, audit and outbox transactionality.
- [x] Security hardening: CSRF tokens, login lockout and rate limiting, per-user and global rate limits on form submissions, security headers, session expiry and rotation, template escaping checks.
- [x] `purge` CLI (abandon idle intakes, expire offers and sessions).
- [x] Error pages with request ids, retry on serialization failures, graceful messages for each failure mode in LLD §14.
- [x] README with setup, run, seed, evaluation and test instructions; update the design docs where the implementation differs.

## Post-v1: trained department classifier (issue #39)

- [x] Router dataset: 1,938 labeled synthetic cases in four splits (train, val, development test, held-out), a validator for leakage and near-duplicates, and `eval/ROUTER_DATASET.md`.
- [x] `training/` package and `clinic-agent train-router`: grouped cross-validation, typo and chatty-text augmentation, calibration check, versioned model artifacts under `models/`.
- [x] `matching/classifier.py` and routing policies v3 to v5 with automatic fallback to the similarity router; `CLASSIFIER_UNAVAILABLE` reason code; per-class probabilities in the routing decision.
- [x] `eval-routing --router both --split test|heldout`, hyperparameter, similarity-embedding and doctor-ranking studies in `docs/reports/`.
- [x] Default switched to the bge-base classifier (policy v5); experiment report in `docs/reports/trained-specialty-router.md`.
- [ ] Clinician review of the router labels and of the red-flag rules (still required before real patient use).
- [ ] Independently authored, de-identified cases to repeat the comparison; clinician-labeled concern-to-doctor matches to validate the doctor-ranking weights.

## Definition of done for v1

All acceptance criteria in the [project spec](2026-10-17-clinic-agent-project-spec.md) §13 hold, the LLM-off and LLM-on flows both pass, the evaluation reports are committed, and a fresh clone can be set up from the README.
