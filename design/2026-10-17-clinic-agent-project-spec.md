# AI Clinic Scheduler — Project Specification

Revision 2. This is the requirements document; the [high-level design](2026-10-17-clinic-agent-hld.md) and [low-level design](2026-10-17-clinic-agent-lld.md) describe how it is built. The first release is called v1 throughout; requirements marked "later" are intentionally not part of v1.

> **Amendment (18 October 2026, issue #39).** Department routing is now chosen by a trained, calibrated classifier on the bge-base embedding (routing policy `routing.v5`, `models/routing_classifier.v3`); the example-phrase similarity scoring and thresholds described below are kept as an automatic fallback (with thresholds re-tuned for bge-base) and as the original v1 behavior. The embedding model default is `BAAI/bge-base-en-v1.5` (768 numbers per text) instead of `bge-small-en-v1.5` (384), and the default `ROUTING_POLICY_FILE` is `routing_policy.v5.yaml`. Statements below about bge-small, 384-number vectors and the v1/v2 thresholds describe the original design. See [matching](../docs/modules/matching.md) and the [experiment report](../docs/reports/trained-specialty-router.md).

## 1. Purpose and scope

Build a clinic scheduling platform where signed-in patients describe their needs in a short intake form, receive appropriate appointment options, book a slot, and manage follow-ups. Clinic staff use an admin dashboard to manage the schedule and contact patients.

**Core principle:** AI assists with intake and routing; it does not diagnose patients, determine clinical urgency autonomously, or make the final clinical decision.

### Goals

- Collect a structured, concise description of the patient's reason for visiting.
- Match patients to an appropriate clinician using clinic-approved rules and semantic similarity, with deterministic fallbacks.
- Offer up to three genuinely available appointment slots and securely confirm the selected slot.
- Let patients and authorized staff view appointments and follow-up history.
- Prefer the same doctor for follow-ups when clinically appropriate and available.
- Keep a reliable audit trail for booking, rescheduling, cancellations, and staff actions.

### Scope of v1

v1 targets a general clinic with one location, in-person visits and two appointment types (consultation and follow-up). The system must be fully functional with the AI components switched off.

| Area | In v1 | Later |
|------|-------|-------|
| Patient intake | Form with a free-text concern and structured fields, an optional LLM-assisted summary, at most one clarification question, and a patient-confirmed summary | Conversational chat interface over the same intake services |
| Matching | Semantic matching over specialties and doctor profiles with hard filters and a General Medicine fallback | LLM re-ranking of the specialty shortlist, enabled only if evaluation shows a gain |
| Scheduling | Working hours, leave, slot generation, atomic booking, cancel, reschedule, status updates, no double-booking | Slot holds with expiry, waitlist and callback, extra sessions, multiple locations, video visits |
| Follow-ups | Follow-up booking linked to the parent appointment, previous doctor preferred | Clinician-recorded follow-up plans, follow-up tasks and contact logs |
| Notifications | In-app notices only; nothing is sent outside the application | Email/SMS confirmations and reminders through a notification worker |
| Staff | Schedule views and filters, appointment management with reasons for overrides, handoff queue | Admin UI for doctors, hours, leave and routing rules (v1 uses seed files and a CLI), exports, monitoring dashboards |
| Security | Server-side RBAC, secure sessions, audit trail | MFA, email/phone verification, SSO |
| Roles | Patient, staff (receptionist), admin | Doctor/clinician role |

### Out of scope for the first release

- Autonomous diagnosis or treatment recommendations.
- Emergency-care management beyond clear escalation guidance.
- E-prescriptions, billing, insurance claims, and full electronic health record (EHR) functionality unless later integrated.
- Autonomous changes to a clinician's schedule or clinical assignment rules.

## 2. Actors and permissions

| Actor | Main capabilities |
|-------|-------------------|
| Patient | Sign in, submit the intake form, view offered slots, book/reschedule/cancel, view own appointments and notices, request follow-up, ask for a receptionist |
| Receptionist (staff) | View clinic schedule, manage appointments, handle the handoff queue, contact patients, handle exceptions |
| Clinic administrator (admin) | Everything staff can do; configures doctors, specialties, availability, appointment types, durations and routing rules (through files and the CLI in v1) |
| Doctor/clinician (later) | View own schedule and relevant intake summary; record follow-up recommendations |
| System | Validate availability, confirm slots, log actions, surface exceptions, write notifications |

Enforce role-based access control (RBAC) on the server. Patients must only access their own records; staff must see only the information required for their role.

## 3. Customer journeys

### 3.1 New patient: intake to booking

1. The patient signs in (required before starting) and opens the booking form.
2. The form explains that it helps arrange appointments, is not an emergency service, and that the description is processed with AI assistance; the patient acknowledges this notice the first time, and the acknowledgement is recorded.
3. The patient writes their concern in free text and fills in structured fields: duration, severity as they perceive it, preferred days and times, optionally a preferred doctor and a language. Ask only what is needed.
4. A deterministic safety gate checks the text for potential emergency warning signs. If present, routine scheduling stops, clinic-approved emergency guidance is shown, and a handoff request is created. The model is never relied on for this.
5. If the description is too vague to route, the patient gets at most one clarification question (proposed by the LLM and validated, or a fixed question) which they may answer or skip. The answer passes through the safety gate too.
6. The system shows a neutral summary and symptom phrases for the patient to review, edit and confirm. If the LLM is unavailable, the patient's own text is used.
7. The matching service identifies eligible specialties and doctors and queries live availability.
8. The system presents up to three available slots including doctor, specialty, date and time, location, any booking instructions, a plain-language reason, and the cancellation policy.
9. The patient selects a slot and confirms. The booking service revalidates availability and atomically confirms the booking.
10. The patient sees the confirmation; the appointment appears in their appointment list and the staff dashboard.

### 3.2 Returning patient: follow-up

1. The patient signs in and chooses "Book follow-up" on a completed appointment.
2. The system verifies the appointment belongs to them and was completed within the follow-up window; otherwise the visit is handled as a new consultation.
3. The form opens pre-linked to the previous doctor and asks what has changed since the last visit; the earlier complaint is not assumed unchanged. The safety gate still applies.
4. The previous doctor is ranked first, subject to eligibility and availability.
5. Offer up to three slots with the same doctor when feasible. If unavailable, explain this and offer other doctors in the same specialty or receptionist assistance.
6. Confirm the new appointment and link it to the prior appointment as a follow-up.

The AI never decides that a follow-up is medically necessary; the patient's request is the trigger (a clinician-recorded plan is a later feature).

### 3.3 Receptionist/admin journey

1. Staff sign in and see a dashboard of today's schedule, upcoming appointments, counts by status, and open handoff requests.
2. Staff open an appointment to view patient contact details, booking status, intake summary, links to prior and follow-up appointments, and audit history. The patient's original wording is behind an explicit, audited expand.
3. Staff can create an appointment for a patient, reschedule, cancel, mark arrival, completion or no-show, and work the handoff queue.
4. Any manual change triggers availability validation, an in-app patient notification, and an audit event; overrides of patient policy require a reason.
5. Staff can filter by date, doctor, status, specialty, and follow-up appointments.

## 4. Functional requirements

### Patient experience

- Form-based symptom intake with a clear, editable summary before booking.
- Patient sign-in before intake; contact details are captured at registration.
- Up to three available choices; fewer are acceptable if fewer valid slots exist. Never fabricate availability.
- View upcoming, past, cancelled, and rescheduled appointments.
- Reschedule/cancel within clinic policy; show the policy before confirmation.
- Follow-up booking linked to a prior appointment.
- In-app confirmation and change notices. The confirmation screen states that no email or text reminders are sent yet (email and SMS reminders are later).
- Accessible mobile-first UI and a persistent fallback to a human receptionist.

### Staff experience

- Day and list views with filters, and patient/appointment search with access controls.
- Create, reschedule, cancel, and update appointment status.
- Work the handoff queue (red-flag, low-confidence, no-slot and patient-requested cases): assign, add notes, resolve.
- See conflicts and failures rather than silently overwriting bookings.
- Manage clinician profiles, specialties, appointment types, working hours, leave, slot duration and booking horizon through seed files and a CLI in v1 (an admin UI is later).
- Record contact attempts and follow-up tasks (later). Export only where authorized and logged (later).

### Operational requirements

- Reliable duplicate-booking prevention enforced by the database.
- Notifications written transactionally with the booking, so a notification problem can never roll back a valid booking.
- Log important actions, routing outcomes, overrides, and errors with structured logs and a request id.
- Support a configured clinic time zone and daylight-saving rules.
- Monitoring dashboards and alerts for booking and notification failures are later; v1 emits named log events from which they can be derived.

## 5. High-level system design

```mermaid
flowchart TB
    subgraph Browser
        PUI[Patient UI: intake form + portal]
        SUI[Staff UI: dashboard]
    end
    subgraph App["FastAPI modular monolith"]
        WEB[Web layer: routes, templates, CSRF, rate limits]
        AUTH[Auth and RBAC]
        ISVC[Intake service]
        SAFE[Safety gate - deterministic]
        ENR[Enrichment client - optional]
        MATCH[Matching engine]
        RERANK[Re-rank stage - optional, off by default]
        AVAIL[Availability and slot generation]
        BOOK[Booking service]
        PORT[Patient appointment service]
        STAFF[Staff operations service]
        AUDIT[Audit service]
        OUTBOX[Notification outbox]
    end
    LLM[(LLM provider - free tier)]
    EMB[Local embedding model]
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
    ISVC --> DB
    MATCH --> DB
    AVAIL --> DB
    BOOK --> DB
    AUDIT --> DB
    OUTBOX --> DB
```

### Main components

- **Frontend:** server-rendered patient intake form and portal, and staff dashboard.
- **Backend API:** authentication, authorization, validation, rate limits, and orchestration entry points.
- **Intake service:** validates the form, runs the safety gate, optionally enriches the text with the LLM, manages the single clarification step, and keeps all workflow state in the database.
- **Safety layer:** deterministic red-flag checks and escalation paths; never depends on an LLM classification.
- **Matching service:** applies clinic-approved eligibility, semantic scoring and ranking rules.
- **Scheduling/booking service:** source of truth for working hours, slot generation, booking, cancellation, and rescheduling.
- **Database:** stores patients, clinicians, availability, appointments, intakes, routing decisions, offers, follow-up links, handoffs, notifications and audit events.
- **Notification outbox:** records messages transactionally; in v1 the only consumer is the in-app notice list.
- **Observability:** structured logs, a health endpoint, and the audit trail.

A **modular monolith** with clear module boundaries is used rather than microservices. Split services only when scale, team ownership, or integration needs justify it.

## 6. Doctor-patient matching

Matching is a constrained ranking problem, not a free-form LLM decision.

### Step A — Build a structured intake

Collect and confirm:

- Main concern in the patient's own words, plus a neutral summary and short symptom phrases.
- Duration, severity as reported, and preferred days and times (structured form fields).
- Potential red flags and whether human review is required.
- Requested doctor, if any; new or follow-up visit; language preference.
- Which fields the patient did not provide, and the extraction confidence.

Do not infer a diagnosis. Preserve the original patient wording alongside the structured summary.

### Step B — Apply eligibility constraints

Exclude doctors who:

- Do not cover the relevant clinic-approved specialty or appointment type.
- Are not working or do not have an eligible slot in the booking window.
- Cannot provide the requested visit mode or location.
- Are not appropriate under clinic-defined age, service, or other routing constraints.

If the system cannot confidently route the request, fall back to the clinic's default specialty (General Medicine), and if that has no slots, to the receptionist queue, rather than guessing.

### Step C — Rank eligible doctors

Specialty selection uses semantic similarity: the patient's summary and symptom phrases (or their own text when no LLM output exists) are embedded locally and compared with clinic-curated example phrases for each specialty. A specialist is chosen only when the match is clearly stronger than General Medicine; otherwise General Medicine is used. Within the chosen specialty, doctors are ranked by an explicit, configurable and versioned policy:

1. Safety/triage disposition and clinic policy.
2. Existing doctor explicitly requested by the patient or recommended for follow-up.
3. Specialty/service fit from the semantic score and clinic-maintained routing rules.
4. Similarity between the concern and the doctor's short clinical-focus profile.
5. Appointment-type fit and availability within the requested window (earliest suitable appointment).
6. Patient preferences (language, time) and fair workload distribution.

Avoid ranking on unsupported medical inference, popularity, seniority, or protected attributes; years of experience and similar signals may be displayed but are not used for ranking. Explain the practical reason for each recommendation (for example, "matches the selected specialty and has an available slot"). An optional LLM re-rank of the eligible specialty shortlist may be added only if evaluation on a clinician-reviewed case set shows a lower wrong-specialist rate than the embedding-only baseline.

### Step D — Generate real options

- Query the scheduling service for eligible slots.
- Rank slots according to patient preferences and clinic policy.
- Return up to three distinct options, spread across times and with at most two from the same doctor; if fewer than three exist, show only those and offer alternatives.
- Recheck the selected slot at booking time. A displayed slot is not guaranteed until confirmed.
- Record why each doctor was selected and which routing policy version was applied.

### Follow-up policy

- Link each follow-up appointment to its parent appointment.
- Prefer the previous doctor when requested or recommended, but do not force that doctor if unavailable or ineligible.
- If the original doctor has no suitable slots, offer other doctors in the same specialty or receptionist review (a waitlist/callback is later).
- The AI must not independently decide that a follow-up is medically necessary; use the patient request or, later, a clinician-recorded plan.

## 7. LLM usage and tool boundaries

The system uses a **bounded workflow**, not an autonomous agent. The application owns the workflow as a status machine; the LLM is an optional helper that has no tools and cannot take actions. The complete intake-to-booking flow must work with the LLM disabled.

```mermaid
flowchart TD
    F[Intake form submitted] --> SAFETY{Safety gate: red flags?}
    SAFETY -- Yes --> HUMAN[Approved guidance + handoff request]
    SAFETY -- No --> ENRICH[Optional LLM enrichment: summary, symptoms, red-flag hint, optional question]
    ENRICH --> CLAR{Too vague?}
    CLAR -- Yes --> Q[One clarification question: answer or skip]
    Q --> SAFETY2[Safety gate on answer]
    SAFETY2 --> SUMMARY
    CLAR -- No --> SUMMARY[Patient reviews, edits, confirms summary]
    SUMMARY --> ROUTE[Matching: filters, semantic scoring, ranking]
    ROUTE --> SLOTS[Availability: up to 3 offers]
    SLOTS --> CHOICE[Patient selects and confirms]
    CHOICE --> BOOK[Booking service: revalidate and commit]
    BOOK --> RESULT[Confirmation, or fresh offers if the slot was taken]
```

### Responsibilities

- **Safety rules:** evaluate explicit clinic-defined escalation criteria on every piece of patient text; return routine, review, or urgent. The LLM may only add a review-level hint, never relax a result.
- **Enrichment (LLM, optional):** neutral one-line summary, symptom phrases, red-flag hint, and optionally one clarification question.
- **Matching:** returns eligible doctors, scores and reason codes using approved rules and local embeddings.
- **Availability:** returns actual bookable slots from the scheduling source of truth.
- **Booking:** creates, reschedules, or cancels appointments after authorization and validation. Only the booking service writes appointments.
- **Notification outbox:** records messages after successful state changes.

### Safeguards

- Use typed schemas and validate every model output server-side; model output is untrusted data.
- The LLM must never write directly to the database or invent doctors, slots, clinical advice, or booking status. Doctors are chosen from a list of real records, never from model text.
- The only model-written text shown to a patient is the clarification question, which is validated (one neutral sentence, no links, no advice or diagnosis wording) and replaced by a fixed question if it fails.
- Cap LLM use at two calls per intake in the default configuration (three only if re-ranking is enabled and routing is ambiguous); fall back to the patient's own text on any failure, timeout or exhausted quota.
- Require explicit patient confirmation before creating or changing a booking, using forms and buttons, not parsed free text.
- Use idempotency keys for booking operations; keep workflow state in the application database.
- Escalate low-confidence, ambiguous, out-of-policy, or safety-sensitive cases to a person.
- Treat patient text as untrusted input; scrub identifiers before sending text to a model and never let it override system rules.
- Version every prompt as an immutable file, record the prompt version, hash and model with each LLM-derived record, and evaluate prompt versions against a labeled case set before changing the active version.
- Use a free-tier provider in v1 (for example Gemini). The free tier is suitable only for development and synthetic data, because the provider may use submitted content to improve its products; real patient use requires a paid tier, a local model, or the LLM disabled.

## 8. Appointment storage and data model

Use a relational database (PostgreSQL) as the source of truth because appointments require transactions, relationships, and conflict prevention.

### Core entities

| Entity | Important fields / purpose |
|--------|----------------------------|
| `UserAccount`, `Session` | Credentials, role (patient, staff, admin), server-side sessions, lockout state |
| `Patient` | Name, date of birth, phone, linked account, AI-notice acknowledgement and version |
| `Doctor` | Profile, short clinical-focus text used for matching, display-only bio, languages, visit modes, active status |
| `Specialty`, `DoctorSpecialty`, `SpecialtyExemplar` | Specialties with age rules and a default flag, doctor-to-specialty mapping, example phrases with embeddings |
| `AppointmentType` | Type (consultation, follow-up), duration, buffer |
| `AvailabilityRule` | Doctor, recurring weekly working hours in clinic-local time, effective dates |
| `AvailabilityException` | Leave and blocked periods (extra sessions are later) |
| `Appointment` | Patient, doctor, start/end, status, type, visit mode, parent appointment, reschedule chain, intake link, idempotency key |
| `Intake` | Patient, kind (new/follow-up), workflow status, the patient's wording and clarification answer, structured fields, neutral summary, symptoms, safety disposition, prompt provenance |
| `RoutingDecision` | Policy version, embedding model, scores, reason codes, outcome, optional re-rank record |
| `SlotOffer` | Server-generated offered slot with expiry and status |
| `HandoffRequest` | Reason, status, assignee, resolution note |
| `Notification` | Transactional outbox row (in-app channel in v1), status, attempts |
| `AuditEvent` | Actor, action, entity, timestamp, reason, request ID; append-only and free of symptom text |
| `FollowUpTask` (later) | Patient, related appointment, due date, owner, status, contact outcome |

Use stable internal IDs and foreign keys. Store timestamps in UTC and retain the clinic time zone for display and scheduling rules. There is no chat transcript table; the intake stores the patient's own wording and a concise summary.

### Appointment lifecycle

```mermaid
stateDiagram-v2
    [*] --> Confirmed: booking commits
    Confirmed --> Rescheduled: new appointment committed
    Confirmed --> Cancelled
    Confirmed --> Completed
    Confirmed --> NoShow
    Rescheduled --> [*]
    Cancelled --> [*]
    Completed --> [*]
    NoShow --> [*]
```

A reschedule creates a new confirmed appointment and marks the old one `rescheduled` in a single transaction; the new slot is secured first, so a failure leaves the original untouched. Slot holds with expiry are later; v1 uses short-lived server-generated offers that are revalidated at confirmation.

### Preventing double bookings

- Generate candidate slots from clinician working hours, appointment duration, buffers, exceptions, and existing bookings.
- On confirmation, lock the doctor row, revalidate the slot, and create the appointment in a single database transaction.
- Enforce database-level exclusion constraints on overlapping time ranges for both the doctor and the patient.
- Add idempotency keys so repeated requests do not create duplicate appointments.
- Treat the booking service, not cached UI results, as authoritative.

## 9. Admin dashboard requirements

### Overview

- Today's and upcoming appointments.
- Counts by confirmed, cancelled, completed, no-show, and rescheduled status.
- Open handoff requests and appointments needing staff attention.
- Booking failures requiring intervention (notification-failure views arrive with real delivery, later).

### Appointment detail

- Patient identity and contact details according to role.
- Date/time, clinician, appointment type, status, and visit mode.
- Concise patient-confirmed intake summary and safety/handoff flags; original wording behind an audited expand.
- Previous and follow-up appointment links.
- Audit history (contact log and reminders are later).

### Staff actions

- Search and filter; open an appointment; reschedule/cancel; mark check-in, completion or no-show; create appointments for patients; work the handoff queue.
- Manual overrides of patient policy require a reason and are audited.
- Do not display full free-text patient wording or sensitive clinical details by default if the summary is sufficient.

## 10. Security, privacy, and clinical safety

Health information is sensitive. Define compliance obligations with the clinic and its operating jurisdiction before launch.

- Use HTTPS in transit and encryption at rest (provided by the deployment's database storage); manage secrets outside source code.
- Apply least-privilege RBAC, Argon2id password hashing, secure server-side sessions, CSRF protection, login rate limiting and lockout. Stronger authentication (MFA) for staff is later and must be added before production use.
- Record access and modifications to sensitive records; audit logs must not duplicate symptoms or other health data.
- Obtain and record notice/consent for processing health data and AI-assisted intake.
- Define data retention (including how long the patient's wording is kept), deletion, export, backup, and incident-response policies before launch.
- Check vendor terms, data residency, retention, and model-training policies before sending health data to an LLM provider; v1's free-tier provider is for synthetic data only.
- Avoid sending direct identifiers or ages to the model; send only scrubbed concern text.
- Provide human escalation and clear emergency instructions approved by the clinic. The red-flag list and wording in v1 are a conservative starting point and must be clinically reviewed before real use.
- Test for prompt injection, data leakage across patients, incorrect routing, and unsafe responses.
- Do not present AI output as a diagnosis or replace clinical triage.

## 11. Non-functional requirements

- **Correctness:** no confirmed double-bookings; booking status is consistent across patient and staff views.
- **Availability:** the whole flow works without the LLM, and receptionist booking works without the AI entirely; notification problems never block booking.
- **Performance:** form submission with an LLM call should complete in a few seconds with a timeout after which the raw text is used; availability and booking operations target well under a second at clinic scale (to be agreed with the clinic).
- **Reliability:** idempotency, transactional audit and outbox writes, backups, and recovery testing before launch.
- **Accessibility:** keyboard navigation, readable language, mobile responsiveness (more languages are later).
- **Explainability:** record why a doctor was selected and which routing policy version, embedding model and prompt version were applied.
- **Maintainability:** typed schemas, migrations, automated tests, versioned prompts and policies, configuration separate from code, and a docstring on every module and function.
- **Cost:** v1 must run on free-tier services only.

## 12. Implementation milestones

| Milestone | Contents |
|-----------|----------|
| M0 Skeleton | Project layout, configuration, database, migrations, authentication and sessions, RBAC, audit service, test harness |
| M1 Scheduling | Specialties, doctors, working hours, exceptions, slot generation, booking/cancel/reschedule/status, constraints, seed data and CLI |
| M2 Portal and staff UI | Patient appointment list and actions, staff schedule, filters, detail, manual changes with reasons; full booking works without AI |
| M3 Safety and intake | Red-flag engine, intake form and status machine, summary editor, handoff queue, LLM enrichment and clarification with graceful fallback |
| M4 Matching | Embedding index, scoring, ranking policy, slot selection, routing records, routing and prompt evaluation harnesses with baseline reports |
| M5 Follow-up and hardening | Follow-up flow, security review, injection and cross-patient access tests, rate limits, purge command |
| M6 Experiments (optional) | Evaluate the re-rank stage against the baseline and decide whether to enable it |
| Later | Chat interface, notification delivery and reminders, follow-up tasks and contact logs, clinician role, admin UI, MFA, integrations |

## 13. Acceptance criteria for v1

- A signed-in patient can complete the intake form, review and edit the summary, see up to three real slots, select one, confirm, and get a booking that appears in their portal and the staff dashboard.
- The same flow succeeds with the LLM disabled, and the default configuration makes at most two LLM calls per intake.
- A vague description produces at most one clarification question, which the patient can skip.
- Two concurrent requests cannot confirm the same clinician/time slot.
- If fewer than three valid slots exist, the system shows only available options and a useful next step.
- The patient portal shows only that patient's appointments and reflects changes promptly.
- A follow-up is linked to its prior appointment and prefers the previous doctor according to policy.
- If the prior doctor is unavailable, the system clearly offers alternatives or staff handoff.
- Red-flag or uncertain cases follow the escalation path rather than normal automated matching.
- Staff can filter the schedule, manage appointments, and work the handoff queue.
- Booking, cancellation, rescheduling, status changes, manual overrides, and sensitive access are auditable.
- Notification problems do not roll back a valid booking.
- Automated tests cover authorization, appointment conflicts, time zones, retries, and the LLM boundary; routing and prompt evaluations have committed baseline reports.

## 14. Key product decisions

### Decided for v1

- General clinic with a handful of specialties, one location, in-person visits, consultation (30 minutes) and follow-up (15 minutes) appointment types.
- Patients must sign in before starting the intake form.
- Free-form intake is replaced by a form plus at most one clarification question; a chat interface is later.
- Booking window of 30 days with at least 2 hours of lead time; patients can cancel or reschedule until 12 hours before the visit, and later changes go through reception; at most 5 future appointments per patient; follow-ups within 90 days of a completed visit.
- No notification provider in v1; in-app notices only.
- Free-tier LLM (Gemini) behind a provider interface, local embeddings, and PostgreSQL.

### Still to be resolved with the clinic

- Actual specialties, locations, hours, durations and time zone (v1 values are placeholders).
- Who defines and approves symptom-to-specialty routing rules and the evaluation labels.
- The emergency warning signs, escalation wording and emergency number the clinic requires.
- Waitlist/callback behavior, notification channels and consent requirements for later releases.
- Whether clinicians enter follow-up plans and where clinical records live.
- Retention period for intake data, and applicable privacy, medical-record, and AI governance requirements.
- Success metrics: booking completion rate, time to book, routing acceptance, staff workload, no-show rate, and safety escalation review results.
