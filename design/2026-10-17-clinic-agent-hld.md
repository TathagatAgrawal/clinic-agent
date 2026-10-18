# AI Clinic Scheduler — High-Level Design (v1)

Status: draft for review (revision 2: form-first intake). Companion documents: [project spec](2026-10-17-clinic-agent-project-spec.md) (source requirements) and [low-level design](2026-10-17-clinic-agent-lld.md) (schemas, algorithms, interfaces).

> **Amendment (18 October 2026, issue #39).** Department routing is now chosen by a trained, calibrated classifier on the bge-base embedding (routing policy `routing.v5`, `models/routing_classifier.v3`); the example-phrase similarity scoring and thresholds described below are kept as an automatic fallback (with thresholds re-tuned for bge-base) and as the original v1 behavior. The embedding model default is `BAAI/bge-base-en-v1.5` (768 numbers per text) instead of `bge-small-en-v1.5` (384), and the default `ROUTING_POLICY_FILE` is `routing_policy.v5.yaml`. Statements below about bge-small, 384-number vectors and the v1/v2 thresholds describe the original design. See [matching](../docs/modules/matching.md) and the [experiment report](../docs/reports/trained-specialty-router.md).

## 1. Purpose

This document describes how v1 of the clinic scheduler is built: the components, how they interact, the key technical decisions and why they were made. v1 is the smallest product that is still completely functional end to end: a signed-in patient fills a short form describing why they want to visit, optionally answers one clarifying question, gets up to three real appointment slots with a suitable doctor, books one, and can later view, reschedule, cancel or book a follow-up; reception staff run the day from a dashboard.

Core principle carried over from the spec: AI assists with intake and routing. It does not diagnose, decide clinical urgency on its own, or make the final clinical decision. Deterministic code owns every decision that matters (safety escalation, eligibility, availability, booking).

### Departure from the spec

The spec describes the patient journey as a chatbot. v1 deliberately replaces the open-ended chat with a short form plus one optional, bounded clarification question. This is more reliable (fixed inputs, no multi-turn state machine, far smaller prompt-injection surface), friendlier for a scheduling task (one screen instead of several round trips), and cheap on a free LLM quota. The intake and matching services are independent of how the text arrives, so a full chat interface can be added later as another front end without changing them.

## 2. Scope of v1

### In scope

- Patient and staff accounts with server-enforced RBAC (roles: patient, staff/receptionist, admin).
- A general clinic: a handful of specialties (seeded: General Medicine, Pediatrics, Dermatology, ENT, Orthopedics), one location, in-person visits, two appointment types (consultation, follow-up).
- Scheduling core: doctor working hours, leave/blocked time, slot generation, atomic booking, cancel, reschedule, status updates, database-enforced no-double-booking.
- Form-based intake: free-text concern plus structured fields (duration, severity as reported, preferred days and times, optional doctor, optional language), a patient-editable and patient-confirmed summary, and at most one LLM-suggested clarification question the patient may answer or skip.
- Deterministic red-flag safety gate with clinic-configurable rules and emergency guidance, plus a receptionist handoff queue for flagged or low-confidence cases.
- Semantic doctor matching when the patient has no doctor preference (section 7), with explicit, versioned, explainable ranking. An optional LLM re-rank stage is specified but disabled by default.
- Follow-up booking linked to the parent appointment, preferring the previous doctor.
- Patient portal: upcoming and past appointments, cancel, reschedule, request follow-up.
- Staff dashboard: day and list views with filters, appointment detail, create/reschedule/cancel/mark status for a patient, handoff queue.
- Append-only audit trail for all state changes and sensitive reads.
- Graceful degradation: the whole flow works with zero LLM calls. If the LLM is unavailable, over quota or disabled, the patient's own text is used directly.

### Deferred (not in v1)

- A conversational chat interface (the spec's chatbot); it can be layered on later over the same services.
- LLM re-ranking in production use (designed, flag off until the evaluation set shows it helps).
- Real SMS/email delivery, reminders and a notification worker; no notification provider is set up in v1, so nothing is sent outside the application. v1 writes notifications to a transactional outbox and shows them in-app (an unread badge in the portal header and a notices page), the booking confirmation screen says plainly that no email or text reminders are sent yet, and staff phone patients for urgent changes. A worker that polls pending outbox rows and calls a provider can be added later without changing booking code.
- Follow-up tasks, contact logs, waitlist/callback, slot holds with expiry.
- Doctor role, clinician-recorded follow-up plans, any EHR functionality.
- Admin UI for doctors, hours, leave and routing rules (managed through seed files and a CLI in v1).
- MFA, email/phone verification, SSO.
- Exports, metrics dashboards and alerting, multi-language, multiple locations, video visits.

## 3. Key decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | Modular monolith: one FastAPI app, server-rendered Jinja2 + HTMX UI, one Postgres database | Smallest thing that meets the requirements; the spec itself recommends it; module boundaries stay clean for later extraction |
| D2 | PostgreSQL 16 as the source of truth, with an exclusion constraint (`btree_gist`) on doctor time ranges | The database, not application code, guarantees no double-booking, even under concurrency |
| D3 | Sync SQLAlchemy 2 + psycopg 3 + Alembic | Simple transactions and constraint-error handling; load is low; LLM calls run in the threadpool |
| D4 | Form-first intake with a code-owned status machine; the LLM is optional and bounded: it summarizes and extracts symptom phrases, flags possible red flags (escalate-only) and may propose one clarifying question | Reliable and testable by construction; works with zero LLM calls; satisfies the spec's tool-boundary rules because the model has no tools and cannot act |
| D5 | LLM provider: Google Gemini API free tier (Flash-class model) behind a provider interface | Free, as required; the interface lets us swap to a paid tier or a local model (for example Ollama) without touching the workflow |
| D6 | Embeddings run locally (`fastembed`, ONNX; `bge-small-en-v1.5` originally, `bge-base-en-v1.5` since the trained router) and not through an API | Free, no rate limits, and patient symptom text never leaves our servers for matching |
| D7 | Patients must sign in before starting the form | Booking already has identity and contact details; the intake links to a patient from the first submission |
| D8 | Doctor selection is rules plus semantic similarity with a deterministic fallback to General Medicine (department choice by a trained, calibrated classifier since 18 October 2026, with the similarity scoring as its fallback); an LLM re-rank of the specialty shortlist exists as a disabled-by-default stage | Explainable, testable, auditable, and consistent with "matching is a constrained ranking problem" in the spec |
| D9 | Forms and buttons for every state-changing step (submit, confirm summary, choose slot, confirm booking, cancel) | No ambiguity parsing free text into actions; explicit confirmation is guaranteed |
| D10 | Audit event and notification outbox rows are written in the same transaction as the state change | Cannot have a booking without its audit trail; notification failure cannot roll back a booking |
| D11 | Hard cap of 2 LLM calls per intake in v1 (enrichment, then one re-extraction after a clarification answer); a third (re-rank) only when explicitly enabled and only for ambiguous routing | Predictable cost against free-tier quotas |

## 4. Architecture

```mermaid
flowchart TB
    subgraph Browser
        PUI[Patient UI: intake form + portal]
        SUI[Staff UI: dashboard]
    end

    subgraph App["FastAPI modular monolith"]
        WEB[Web layer: routes, templates, CSRF, rate limits]
        AUTH[Auth and RBAC]
        subgraph Intake["Intake and matching"]
            ISVC[Intake service - status machine]
            SAFE[Safety gate - deterministic rules]
            ENR[Enrichment client - optional]
            MATCH[Matching engine]
            RERANK[Re-rank stage - optional, off by default]
        end
        subgraph Sched["Scheduling"]
            AVAIL[Availability / slot generator]
            BOOK[Booking service]
        end
        PORT[Patient appointment service]
        STAFF[Staff operations service]
        AUDIT[Audit service]
        OUTBOX[Notification outbox]
    end

    LLM[(Gemini API - free tier)]
    EMB[Local embedding model - fastembed]
    DB[(PostgreSQL)]

    PUI --> WEB
    SUI --> WEB
    WEB --> AUTH
    WEB --> ISVC
    WEB --> PORT
    WEB --> STAFF
    ISVC --> SAFE
    ISVC --> ENR
    ENR --> LLM
    ISVC --> MATCH
    MATCH --> EMB
    MATCH --> RERANK
    RERANK --> LLM
    MATCH --> AVAIL
    ISVC --> BOOK
    PORT --> BOOK
    STAFF --> BOOK
    BOOK --> AVAIL
    BOOK --> AUDIT
    BOOK --> OUTBOX
    STAFF --> AUDIT
    AUTH --> DB
    ISVC --> DB
    MATCH --> DB
    AVAIL --> DB
    BOOK --> DB
    AUDIT --> DB
    OUTBOX --> DB
```

### Component responsibilities

| Component | Responsibility |
|-----------|----------------|
| Web layer | Routing, HTMX partials, session cookie, CSRF, input size limits, per-user and global rate limits (the global limit also protects the free LLM quota) |
| Auth and RBAC | Registration, login, sessions, lockout, role checks, and object-level ownership checks (patients only ever see their own rows) |
| Intake service | Owns the intake status machine and all transitions; validates the form; runs the safety gate; calls enrichment when available; manages the single clarification step; persists everything in the database |
| Safety gate | Pure-code red-flag evaluation over every piece of patient-supplied text, before and independent of the LLM; the LLM can only escalate, never relax |
| Enrichment client | Sends the scrubbed concern text to the LLM and validates a strict JSON response (summary, symptom phrases, red-flag hint, optional clarification question); failure means "use the patient's own text" |
| Matching engine | Hard eligibility filters, semantic specialty and doctor scoring, ranking policy, slot selection of up to three diverse options; records a routing decision for explainability |
| Re-rank stage | Optional, disabled by default; reorders the already-eligible specialty shortlist in ambiguous cases only |
| Availability | Single source of truth for bookable slots: working hours minus leave minus existing bookings, evaluated in the clinic time zone |
| Booking service | The only writer of appointments: book, cancel, reschedule, status changes, with policy checks, idempotency, audit and outbox in one transaction |
| Patient appointment service and staff operations service | Thin query and command layers over the booking service with role-appropriate views |
| Audit service | Append-only event log containing no symptom text |
| Notification outbox | Rows describing messages to send; v1 surfaces them in the patient portal only |

## 5. Key flows

### 5.1 New patient: intake to booking

```mermaid
sequenceDiagram
    actor P as Patient
    participant W as Web + Intake service
    participant S as Safety gate
    participant L as Gemini (optional)
    participant M as Matching
    participant A as Availability
    participant B as Booking
    participant D as Postgres

    P->>W: submits intake form (authenticated)
    W->>S: evaluate concern text
    alt urgent or review red flag
        S-->>W: URGENT / REVIEW
        W-->>P: emergency guidance or "team will contact you", handoff request created
    else routine
        W->>L: scrubbed concern text
        L-->>W: summary, symptoms, red-flag hint, optional clarification question
        Note over W,L: any failure means the patient's own text is used
        opt clarification needed
            W-->>P: one question (answer or skip)
            P->>W: answer
            W->>S: evaluate answer
            W->>L: re-extract from combined text, no further questions
        end
        W-->>P: editable summary
        P->>W: confirms summary
        W->>S: re-evaluate confirmed text
        W->>M: match(intake, patient age)
        M->>A: slots for top-ranked doctors
        A->>D: rules, leave, existing bookings
        M-->>W: up to 3 persisted slot offers + reasons
        W-->>P: offers (doctor, specialty, time, policy)
        P->>W: selects offer, then confirms
        W->>B: book_from_offer(offer_id)
        B->>D: one transaction: lock doctor, revalidate, insert appointment, audit, outbox
        alt slot taken meanwhile
            B-->>W: SlotUnavailable
            W-->>P: apology and fresh offers
        else success
            B-->>W: confirmed appointment
            W-->>P: confirmation
        end
    end
```

### 5.2 Follow-up

The patient clicks "Book follow-up" on a completed appointment in the portal. The parent appointment must belong to the patient and be completed within the follow-up window (default 90 days); otherwise the visit is handled as a new consultation. The same form opens in follow-up mode, pre-set to the previous doctor and asking what has changed since the last visit, still passing through the safety gate. Matching then ranks the previous doctor first if they are active and have slots. If they have none, the patient is told so and offered other doctors in the same specialty or a receptionist request. The resulting appointment carries `parent_appointment_id`. The AI never decides a follow-up is medically necessary; the patient's request is the trigger.

### 5.3 Staff

Staff sign in to a dashboard showing today's schedule, upcoming appointments, counts by status and the open handoff queue. They can filter by date, doctor, status and specialty, open an appointment (patient contact details, intake summary, flags, links to parent and follow-up appointments, audit history), and create, reschedule, cancel or mark checked-in, completed and no-show. Every manual change re-validates availability, requires a reason when it overrides patient policy, writes an audit event and queues a patient notification.

### 5.4 Reschedule and cancel (patient)

Cancellation and rescheduling are self-service until the cutoff (12 hours before the start, configurable). The policy is shown on the confirmation screen. Inside the cutoff the patient is directed to the receptionist, who can override with a recorded reason. A reschedule is one transaction: the new slot is validated first, then the old appointment is marked `rescheduled` and the new one inserted (the exclusion constraints enforce availability) inside a savepoint; if anything fails nothing changes.

## 6. LLM strategy

### 6.1 Provider and the free-tier requirement

v1 uses the Gemini API free tier with a pinned Flash-Lite model (default `gemini-3.5-flash-lite`, with `gemini-3.1-flash-lite` as the fallback when the primary is rate limited or retired). The first choice, `gemini-2.5-flash`, turned out to be closed to new users (the API returns 404), so model names must be re-verified against the live model list whenever they are changed: Google retires models quickly, and `*-latest` aliases are avoided because they change behavior silently. Free-tier availability was confirmed on Google's pricing page; per-model free-tier request limits are shown only inside AI Studio. Anthropic's API is paid and not free, so it is not used. Everything provider-specific sits behind a small `LLMClient` protocol with three implementations: Gemini, a deterministic fake for tests, and (later, optionally) a local-model client.

Prompts are versioned files under `prompts/` (one immutable file per version), selected by a config file, and the prompt name, version, content hash and model are stored with every LLM-derived record. A dedicated evaluation command compares prompt versions on a labeled case set (schema validity, red-flag recall, clarification quality, faithfulness, injection resistance and downstream routing accuracy against the raw-text baseline), and a version is promoted only if it does not regress on those measures. Details are in the LLD, sections 9.4 and 10.7.

### 6.2 Calls per intake

| Situation | LLM calls |
|-----------|-----------|
| LLM disabled, unavailable or over budget | 0 (patient's own text is used for the summary and matching) |
| Clear description | 1 (enrichment) |
| Vague description and the patient answers the clarification question | 2 (enrichment, then re-extraction with the answer; no further questions allowed) |
| Re-rank enabled and routing is ambiguous | up to 3 (not in the default configuration) |

An in-process budget guard (requests per minute and per day, configurable) skips the LLM before the provider starts rejecting calls, so quota exhaustion is invisible to patients apart from a plainer summary.

### 6.3 Privacy caveat (important)

Gemini's free tier terms allow Google to use submitted content to improve its products, and the paid tier does not. The spec requires vetting vendor terms before sending health data to an LLM. Therefore: the free tier is acceptable for development, demos and synthetic data only. Before real patients use the system, either move the Gemini client to a paid project (config change, no code change), disable the LLM entirely (the system still works), or use a local model behind the same interface. In every case the design minimizes what the model sees: never the patient's name, date of birth, contact details, age or account identifiers; a best-effort scrubber masks emails, phone numbers and long digit strings in free text; the model gets only the concern text (plus the question and answer in the second call). Real-patient launch is gated on this decision (see section 15).

### 6.4 What the LLM does and does not do

| The LLM does | The LLM never does |
|--------------|--------------------|
| Write a neutral one-line summary of the concern and extract short symptom phrases, to improve the embedding query and the staff view | Choose a doctor, a slot, or any booking action |
| Raise a `red_flag_suspected` hint, which can only escalate to human review | Lower or override the deterministic safety result |
| Propose at most one clarification question when the description is too vague to route (validated, with a fixed fallback question) | Answer patient questions, give advice, or write anything else shown to the patient |
| (Optional, off by default) reorder the eligible specialty shortlist in ambiguous routing cases | Call tools, read or write the database, or see identifiers |

The clarification question is the one place the model writes patient-facing text. It is constrained: a single sentence of at most 200 characters ending in a question mark, no links, neutral wording that does not suggest a diagnosis or give advice, and if it fails validation the clinic's fixed question is shown instead. The patient may skip it. Because model output is otherwise a validated schema consumed by code that treats every field as untrusted, a prompt-injection attempt can at worst produce an odd summary or question, and the patient reviews and can edit the summary before anything is matched.

## 7. Doctor matching (no stated preference)

Full algorithm and formulas are in the LLD.

1. Hard filters, deterministic: active doctor, supports the visit mode and appointment type, age eligibility for the specialty, has bookable slots in the window. Semantic similarity never overrides these.
2. Specialty scoring, semantic: the neutral summary plus symptom phrases (or the patient's own text when no LLM output exists) are embedded locally. Each specialty has a clinic-curated description and a list of typical reasons for visiting ("persistent cough", "skin rash", "ear pain", "sprained ankle"), each embedded separately. The specialty score is the mean of its top-2 exemplar similarities, which is more robust than comparing against one blurry description.
3. Confidence-gated routing: a specialist is chosen only when the top specialty score clears a high threshold and beats General Medicine by a margin. Otherwise the patient is routed to General Medicine, the clinic's default entry point (a configured clinic rule, not a guess), and the decision is marked low confidence. If General Medicine has no slots either, the case goes to the receptionist queue. Thresholds are initial values to be tuned on the evaluation set (cosine scores from small embedding models are compressed, so raw numbers must be calibrated, not assumed).
4. Doctor scoring within the chosen specialty (or specialties, when two are within a small margin): a weighted sum of specialty score, similarity between the concern and the doctor's short clinical-focus profile (conditions they see, areas of interest), earliness of the first suitable slot, and workload balance. Years of experience and other prestige signals are displayed but deliberately not used for ranking, which avoids seniority or popularity bias as the spec requires. A language preference stated by the patient is used; protected attributes are not.
5. Overrides: a doctor the patient selected in the form, or the previous doctor for a follow-up, is ranked first if eligible and available.
6. Slot selection: pick up to three options, at most two from the same doctor and spread across different times or days, so the patient gets a real choice rather than three consecutive slots.
7. Explainability: every decision is stored with the policy version, embedding model version, specialty and doctor scores and reason codes (no symptom text), and the patient sees a plain-language reason such as "Matches General Medicine for your concern; earliest availability".

### Optional LLM re-rank (disabled by default)

An LLM can read multi-symptom or indirectly phrased text better than cosine similarity, so a re-rank stage is specified, but it is not enabled until evidence supports it. Constraints: it works at specialty level only, on the shortlist that already passed the hard filters; it sees specialty descriptions and embedding scores but no doctor names or patient identifiers; its output is a closed ordering of the given ids plus a confidence level, and code rejects any id outside the shortlist; it runs only when the embedding result is ambiguous (top specialties close, or the best score between the low and high thresholds); on error, timeout or low confidence the embedding result stands; both rankings are recorded in the routing decision. It is adopted only if the evaluation harness shows a lower wrong-specialist rate without a higher fallback rate than the embedding-only baseline, using clinician-reviewed labels.

A vector database is unnecessary at this scale (tens of doctors, a few hundred exemplars): embeddings are stored in Postgres and held in memory as a NumPy matrix. A labeled evaluation set of concern-to-acceptable-specialty cases runs as a test and reports top-1, top-2, fallback and wrong-specialist rates.

## 8. Data model overview

```mermaid
erDiagram
    USER_ACCOUNT ||--o| PATIENT : "is"
    USER_ACCOUNT ||--o{ SESSION : has
    PATIENT ||--o{ INTAKE : submits
    INTAKE ||--o{ ROUTING_DECISION : "routed by"
    INTAKE ||--o{ SLOT_OFFER : presents
    PATIENT ||--o{ APPOINTMENT : books
    DOCTOR ||--o{ APPOINTMENT : "sees"
    APPOINTMENT_TYPE ||--o{ APPOINTMENT : classifies
    APPOINTMENT ||--o| APPOINTMENT : "parent (follow-up)"
    APPOINTMENT ||--o| APPOINTMENT : "rescheduled to"
    INTAKE ||--o| APPOINTMENT : "attached to"
    DOCTOR ||--o{ DOCTOR_SPECIALTY : has
    SPECIALTY ||--o{ DOCTOR_SPECIALTY : covers
    SPECIALTY ||--o{ SPECIALTY_EXEMPLAR : "described by"
    DOCTOR ||--o{ AVAILABILITY_RULE : works
    DOCTOR ||--o{ AVAILABILITY_EXCEPTION : "blocked by"
    APPOINTMENT ||--o{ NOTIFICATION : triggers
    PATIENT ||--o{ HANDOFF_REQUEST : raises
    INTAKE ||--o{ HANDOFF_REQUEST : "may raise"
    USER_ACCOUNT ||--o{ AUDIT_EVENT : performs
```

Principles: UUID primary keys and real foreign keys; all instants stored as UTC `timestamptz`; recurring working hours stored as local wall-clock times plus the clinic time zone from configuration so daylight-saving changes are handled correctly; the intake stores the patient's own wording, the clarification answer and a concise structured summary. There is no chat transcript table. Column-level detail is in the LLD.

## 9. Policies (initial defaults, all configurable)

These are my proposed defaults because no clinic has defined them yet. The red-flag list in particular is a conservative starting point that must be reviewed and approved by a clinician before any real patient use.

| Policy | Default |
|--------|---------|
| Time zone | One clinic time zone from configuration (`CLINIC_TIMEZONE`); every displayed time states it |
| Slot grid | Start times on a 15-minute grid |
| Appointment types | Consultation 30 min; follow-up 15 min; per-type buffer (default 0) |
| Minimum lead time | 2 hours; no same-hour bookings |
| Booking horizon | 30 days; initial search covers 14 days and widens to 30 if fewer than three options are found |
| Patient cancel/reschedule | Free until 12 hours before start; later changes go through reception; staff may override with a recorded reason |
| Active future appointments per patient | Maximum 5, to limit abuse |
| Follow-up window | Parent appointment completed within the last 90 days |
| Offered slots | Up to 3, valid for 30 minutes; an offer is not a hold, availability is re-checked at confirmation |
| Intake abandonment | An unfinished intake is marked abandoned after 24 hours |
| Intake retention | Kept with the appointment record; the long-term retention period is a clinic/legal decision |
| Emergency guidance | Configurable local emergency number and clinic-approved wording (placeholder in v1) |

### Red-flag safety gate (overview)

Two deterministic tiers, evaluated on the concern text, the clarification answer and any edited summary text, using a versioned rules file (keyword and phrase patterns after normalization). The design deliberately errs towards over-escalation: a false positive costs a receptionist a phone call, a false negative is a safety failure.

- Urgent: chest pain or pressure, trouble breathing, stroke signs (face drooping, slurred speech, sudden one-sided weakness), severe or uncontrolled bleeding, loss of consciousness or seizure, signs of severe allergic reaction, sudden severe headache or vision loss, head injury with confusion, coughing or vomiting blood, suspected poisoning or overdose, pregnancy with bleeding or severe pain, fever or breathing trouble in a newborn, thoughts of self-harm or suicide (with crisis-line wording). Result: routine scheduling stops, emergency guidance is shown, and a handoff request is created.
- Review: situations a person should look at before booking, such as symptoms in infants, recent surgery or procedure complications, worsening or rapidly progressing symptoms, and anything the LLM flags. Result: automated booking stops and the case goes to the receptionist queue with a clear message to the patient.

## 10. Security and privacy

- Passwords hashed with Argon2id; opaque server-side sessions in an HttpOnly, SameSite=Lax, Secure cookie that are replaced at every login; an HMAC-bound CSRF token on every state-changing request, including login; account lockout after repeated failures and rate limits on login and registration; a strict content security policy, no-store caching of pages and other hardening headers; and a refusal to start in production with a weak session secret.
- RBAC enforced in server dependencies; patient-scoped queries always filter by the authenticated patient's id, and another patient's resource returns 404, not 403.
- Secrets only in environment variables or an untracked `.env`; HTTPS terminates at the deployment edge; encryption at rest is provided by the database volume or managed service in deployment (application-level column encryption is deferred).
- Audit events never contain symptoms or free text; they reference entities by id. Staff views show the intake summary by default; the patient's original wording is behind an explicit, audited expand.
- Patient consent: a notice describing AI-assisted intake and health-data processing is shown on the form and the acknowledgement (with a notice version and timestamp) is recorded before the first submission.
- Patient text is untrusted everywhere: length-capped, scrubbed before the LLM, rendered with auto-escaping, and never interpreted as instructions.
- Known v1 gaps, stated plainly: no MFA for staff, no email or phone verification, no application-level encryption of columns, and the free-tier LLM caveat in section 6.3.

## 11. Non-functional approach

| Concern | Approach |
|---------|----------|
| Correctness | Exclusion constraints on doctor and on patient time ranges; a doctor-row lock plus revalidation inside the booking transaction; idempotency keys; concurrency tests |
| Availability | Receptionist-assisted booking works without the AI; the intake works without the LLM; notifications are outbox-based and never block booking |
| Performance | Form submission is dominated by at most one LLM call (target a few seconds, with a timeout after which the raw text is used); availability and booking queries are indexed and target well under a second at clinic scale |
| Observability | Structured JSON logs with a request id on every line, `/healthz`, and explicit log events for booking failures, LLM fallbacks, escalations and routing outcomes; metrics and alerting are deferred |
| Accessibility | Server-rendered semantic HTML, keyboard-operable controls, mobile-first layout, plain language |
| Maintainability | Typed Pydantic schemas, Alembic migrations, configuration separated from code, a docstring on every module and function, ruff for lint and format |

## 12. Deployment

Local development: a locally installed PostgreSQL 16 (Homebrew on macOS) holds a development and a test database; the app runs under `uv run`. A single container image plus a managed or self-hosted Postgres is enough for a first clinic deployment, behind a TLS-terminating reverse proxy. Configuration comes from environment variables (`DATABASE_URL`, `GEMINI_API_KEY`, `CLINIC_TIMEZONE`, session secret, and so on). The embedding model files are downloaded at image build time so cold starts do not depend on the network. The free-tier Gemini key is a development credential; production use with real patient data requires the decision in section 6.3.

## 13. Delivery plan

| Milestone | Contents | Exit criteria |
|-----------|----------|---------------|
| M0 Skeleton | Project layout, config, local PostgreSQL, Alembic baseline, auth and sessions, RBAC dependencies, audit service, test harness | Register, log in, role-gated hello pages, migrations run in CI |
| M1 Scheduling | Specialties, doctors, rules, exceptions, slot generator, booking service (book, cancel, reschedule, status), constraints, seed data and CLI | Concurrency and DST tests pass; no double-booking under parallel requests |
| M2 Portal and staff UI | Patient appointment list and actions, staff schedule, filters, appointment detail, manual create/reschedule/cancel with reasons | Full booking possible without any AI, by patient and by staff |
| M3 Safety and intake | Red-flag engine, intake form and status machine, summary editor, handoff queue, LLM client with enrichment and the clarification step | Form to confirmed summary works with the LLM on and off; red-flag corpus passes; LLM outage degrades to raw text |
| M4 Matching | Embedding index, specialty and doctor scoring, ranking policy, slot selector, routing decision records, routing and prompt evaluation harnesses | Form to confirmed booking works end to end; baseline (raw text) and `enrich@v1` evaluation reports generated |
| M5 Follow-up and hardening | Follow-up flow, security review against section 10, injection and cross-patient access tests, rate limits, purge CLI | Acceptance criteria met (section 14) |
| M6 Experiments (optional) | Re-rank stage evaluated against the M4 baseline; decide whether to enable | Evaluation shows a measurable gain, or the stage stays off |

## 14. Acceptance criteria for v1

Adapted from spec section 13, minus deferred features:

- A signed-in patient can complete the intake form, review and edit the summary, see up to three real slots, select one, confirm, and get a booking that appears in their portal and the staff dashboard.
- The same flow succeeds with the LLM disabled.
- A vague description produces at most one clarification question, which the patient can skip; the flow never makes more than 2 LLM calls in the default configuration.
- Two concurrent requests cannot confirm the same doctor and time; the loser sees a clear message and fresh options.
- If fewer than three valid slots exist, only those are shown with a useful next step (wider window, other doctors, or receptionist request); availability is never fabricated.
- A patient can only ever read or change their own appointments, intakes and offers.
- A follow-up links to its parent and prefers the previous doctor, with clear alternatives or a receptionist handoff when they are unavailable.
- Red-flag and low-confidence cases bypass automated matching and follow the escalation path.
- Staff can filter the schedule, manage appointments (with reasons for overrides) and work the handoff queue.
- Booking, cancellation, rescheduling, status changes, manual overrides and staff reads of patient detail are audited.
- Notification (outbox) problems never roll back a valid booking.
- Automated tests cover authorization, appointment conflicts, time zones including DST, idempotent retries and the LLM boundary.

## 15. Risks and open items

| Item | Risk or decision needed | Mitigation or owner |
|------|-------------------------|---------------------|
| Free-tier data use | Gemini free tier may use inputs to improve Google products; unsuitable for real patient data | Synthetic data until switched to paid tier, a local model, or LLM disabled; gate in launch checklist |
| Free-tier limits and model churn | Quotas and model names change; outages possible | Budget guard, Flash-Lite fallback, zero-LLM fallback path, provider interface |
| LLM-written clarification question | Could be leading or inappropriate | Strict validation, fixed fallback question, skippable, no tools, safety gate on the answer |
| Red-flag list and emergency wording | Authored by me as a conservative starting point | Needs clinician approval before real use |
| Routing quality | Embedding similarity is noisy for vague or multi-symptom text | Confidence gating, General Medicine default, evaluation set with clinician-reviewed labels, optional re-rank behind a flag |
| Clinic facts | Time zone, emergency number, specialties, durations, hours are placeholders | Set in configuration and seed files; confirm with the clinic |
| Retention and legal | Intake retention period, consent wording, jurisdictional compliance | Clinic and legal decision before launch |
| Staff authentication | No MFA in v1 | Add before production use; session and role design already supports it |
| Patient verification | Email is not verified in v1 | Staff verify identity at check-in; add email verification with the notification worker |
