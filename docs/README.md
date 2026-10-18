# AI Clinic Scheduler: code documentation

These documents explain how the code works, module by module. Each one starts with a plain-English summary for anyone who wants to understand what the module is for, and continues with the technical details for people who will read or change the code. Diagrams are written in [Mermaid](https://mermaid.js.org/) and render on GitHub and in most Markdown viewers.

The [design/](../design/) folder holds the decisions and requirements (what to build and why); this folder describes what was actually built and how it behaves. When the two disagree, the code and these documents are right and the design documents carry notes where the implementation differs.

## What the system does

Patients sign in, describe in a short form why they want to see a doctor, and are offered up to three real appointment times with a suitable doctor. They confirm one and it is booked. Reception staff see and manage the same schedule, handle cases that need a person, and can book on a patient's behalf. An AI model helps in a small, strictly bounded way (a neutral summary, an optional clarifying question, and optionally a second opinion on which department fits), but safety checks, availability and booking are always decided by ordinary code, and everything works with the AI switched off.

## Architecture at a glance

```mermaid
flowchart TB
    subgraph Browsers
        P["Patient browser"]
        S["Staff browser"]
    end

    subgraph App["FastAPI application (modular monolith)"]
        W["web: middleware, CSRF, templates, error pages"]
        subgraph Pages["Page modules (routes and thin services)"]
            AU["auth"]
            IN["intake"]
            PO["portal"]
            ST["staff"]
            HA["handoff"]
        end
        subgraph Domain["Domain services (the rules)"]
            SA["safety"]
            MA["matching"]
            SC["scheduling"]
            BO["booking"]
        end
        subgraph Support["Support"]
            LL["llm"]
            AD["audit"]
            NO["notifications"]
            DB["db: models, sessions, retry"]
        end
    end

    PG[("PostgreSQL")]
    GEM["Gemini API (optional)"]
    EMB["Local embedding model"]

    P --> W
    S --> W
    W --> AU
    W --> IN
    W --> PO
    W --> ST
    W --> HA
    IN --> SA
    IN --> LL
    IN --> MA
    IN --> BO
    PO --> BO
    ST --> BO
    MA --> SC
    MA --> EMB
    MA --> LL
    BO --> SC
    BO --> AD
    BO --> NO
    LL --> GEM
    AU --> DB
    SC --> DB
    BO --> DB
    AD --> DB
    NO --> DB
    DB --> PG
```

The layering rule is simple: routes talk HTTP, services hold the rules, models describe the tables. Routes never contain business logic, services never touch HTTP, and only the booking service writes appointments.

## How a request travels

```mermaid
sequenceDiagram
    participant B as Browser
    participant M as Middleware
    participant D as Dependencies
    participant R as Route function
    participant S as Service
    participant DB as PostgreSQL

    B->>M: HTTP request
    M->>M: bind request id, ensure CSRF cookie
    M->>D: verify CSRF token (non-GET only)
    D->>D: open DB session, resolve session cookie to an Actor, check role
    D->>R: call the route with session and actor
    R->>S: service call with session and actor
    S->>DB: queries and writes (no commit)
    S-->>R: result or a typed domain error
    R-->>D: render page or redirect
    D->>DB: commit (or roll back on error)
    D-->>M: response
    M-->>B: response with security headers and request id
```

Two conventions matter everywhere. First, one request is one database transaction: services never commit, and the session dependency commits after the route returns (before the response is sent) or rolls everything back on an error. That is how an audit event, a notification and a booking always succeed or fail together. Second, services receive an explicit `Actor` (who is acting and in what role) and never read request globals, so every rule can be tested without a web server.

## Module guide

| Module | What it is for | Document |
|--------|----------------|----------|
| app core | App factory, settings, YAML configuration, clock helpers, logging | [app-core](modules/app-core.md) |
| cli and operations | The `clinic-agent` command, seeding reference data, housekeeping | [cli-and-operations](modules/cli-and-operations.md) |
| db | Tables, sessions, transactions, migrations, database-level guarantees | [db](modules/db.md) |
| auth | Registration, login, sessions, lockout, roles | [auth](modules/auth.md) |
| audit | The append-only record of who did what | [audit](modules/audit.md) |
| notifications | The outbox that carries messages to patients | [notifications](modules/notifications.md) |
| scheduling | Working out which times are really free | [scheduling](modules/scheduling.md) |
| booking | The single place appointments are created and changed | [booking](modules/booking.md) |
| safety | Deterministic detection of emergency wording | [safety](modules/safety.md) |
| intake | The request workflow from the form to a confirmed summary | [intake](modules/intake.md) |
| llm | The optional AI model: client, prompts, guards | [llm](modules/llm.md) |
| matching | Choosing a department (with a trained classifier, falling back to example-phrase similarity) and a doctor, and offering real times | [matching](modules/matching.md) |
| handoff | The staff queue for cases that need a person | [handoff](modules/handoff.md) |
| portal | The patient's own appointments and notices | [portal](modules/portal.md) |
| staff | The reception dashboard, schedule and manual booking | [staff](modules/staff.md) |
| directory | Doctor details for pickers, offers and the Our doctors page | [directory](modules/directory.md) |
| admin | Administrator screens for doctors, hours, time off and appointment types | [admin](modules/admin.md) |
| web | Middleware, CSRF, templates, error handling | [web](modules/web.md) |
| evaluation | Measuring routing quality and comparing prompt versions | [evaluation](modules/evaluation.md) |

For the end-to-end journeys that cross several modules (a new booking, a follow-up, a reschedule, an emergency, staff booking), see [flows](flows.md).

## Reading order

If you are new to the project, read [flows](flows.md) first, then [intake](modules/intake.md), [matching](modules/matching.md), [scheduling](modules/scheduling.md) and [booking](modules/booking.md): together they are the heart of the product. Read [db](modules/db.md) for the data model and [web](modules/web.md) for how pages are served and protected.

## Glossary

| Term | Meaning |
|------|---------|
| Actor | The identity performing an operation: a patient, staff member, admin, the system, or an anonymous visitor |
| Intake | A patient's request for a visit and its progress through the workflow |
| Disposition | The outcome of a safety check: routine, review (a person must look) or urgent (emergency guidance) |
| Offer | A time the system proposes. It is saved so a later click can be trusted, but it is not a reservation |
| Slot | A free time for one doctor, generated from working hours minus leave and bookings |
| Handoff | A case passed to reception because automation should not handle it |
| Outbox | A table of messages written in the same transaction as the change that caused them |
| Idempotency key | A token that makes a repeated request return the original result instead of repeating the action |
| Exemplar | A short example phrase ("ear pain") used to describe what a specialty treats. The similarity router compares a concern with them; the trained classifier is the default and learns from labeled concerns instead |
| Classifier router | The small trained model that chooses a department from a concern's embedding and the patient's age band, with a probability for each department; it falls back to the similarity router if it cannot be used |
| Out of scope | A training class for concerns whose specialty this clinic does not have; such a concern goes to General Medicine |
| Calibration | Whether a model's stated confidence matches how often it is right; the classifier's probabilities are checked for it |
| Raw path | Using the patient's own words when the AI is off or fails |
| Policy version | The numbered file that selects the routing method and its thresholds (the default, `routing_policy.v5.yaml`, uses the classifier); changing values means a new version |
