# db: tables, sessions, transactions and migrations

Files: `db/base.py`, `db/engine.py`, `db/session.py`, `db/retry.py`, `db/models/*`, plus `alembic/`.

## In plain English

The database is the single source of truth. Everything the system remembers (accounts, doctors, working hours, appointments, patients' requests, the audit trail) is stored in PostgreSQL, and this module describes those tables to the Python code and manages how the code talks to them.

Two ideas make the rest of the system trustworthy. First, **each web request is one transaction**: either everything that happened during the request is saved, or none of it is. Second, **the database itself refuses impossible states**, such as two appointments for one doctor at the same time, so even a bug in the application cannot create a double booking.

## The data model

```mermaid
erDiagram
    USER_ACCOUNT ||--o| PATIENT : "has profile"
    USER_ACCOUNT ||--o{ SESSION : "signs in with"
    PATIENT ||--o{ INTAKE : submits
    PATIENT ||--o{ APPOINTMENT : books
    PATIENT ||--o{ NOTIFICATION : receives
    PATIENT ||--o{ HANDOFF_REQUEST : raises
    DOCTOR ||--o{ APPOINTMENT : sees
    DOCTOR ||--o{ DOCTOR_SPECIALTY : covers
    SPECIALTY ||--o{ DOCTOR_SPECIALTY : "is covered by"
    SPECIALTY ||--o{ SPECIALTY_EXEMPLAR : "is described by"
    DOCTOR ||--o{ AVAILABILITY_RULE : "works to"
    DOCTOR ||--o{ AVAILABILITY_EXCEPTION : "is blocked by"
    APPOINTMENT_TYPE ||--o{ APPOINTMENT : classifies
    INTAKE ||--o{ ROUTING_DECISION : "explained by"
    INTAKE ||--o{ SLOT_OFFER : presents
    INTAKE ||--o{ HANDOFF_REQUEST : "may raise"
    INTAKE ||--o| APPOINTMENT : "resolved by"
    APPOINTMENT ||--o| APPOINTMENT : "follow-up of"
    APPOINTMENT ||--o| APPOINTMENT : "rescheduled to"
    APPOINTMENT ||--o{ NOTIFICATION : triggers

    USER_ACCOUNT {
        uuid id PK
        citext email UK
        text role
        int failed_login_count
        timestamptz locked_until
    }
    PATIENT {
        uuid id PK
        text full_name
        date date_of_birth
        text ai_notice_version
    }
    DOCTOR {
        uuid id PK
        text display_name
        text focus_text
        real_array focus_embedding
        bool is_active
    }
    SPECIALTY {
        uuid id PK
        text code UK
        int min_age
        int max_age
        bool is_default
    }
    APPOINTMENT {
        uuid id PK
        timestamptz start_at
        timestamptz end_at
        timestamptz blocked_until
        text status
        text idempotency_key UK
        int version
    }
    INTAKE {
        uuid id PK
        text kind
        text status
        text patient_wording
        text concern_summary
        text safety_disposition
    }
    SLOT_OFFER {
        uuid id PK
        timestamptz start_at
        timestamptz expires_at
        text status
    }
    AUDIT_EVENT {
        bigint id PK
        text action
        text entity_type
        text request_id
        jsonb metadata
    }
```

`AUDIT_EVENT` has no foreign keys on purpose: it records who did what even if the thing or the person is later removed, and it only ever stores identifiers, never symptom text.

### Tables by theme

| Theme | Tables | Notes |
|-------|--------|-------|
| Identity | `user_account`, `session`, `patient` | Staff and admins have an account but no patient row. Only a hash of the session token is stored |
| Clinic directory | `specialty`, `specialty_exemplar`, `doctor`, `doctor_specialty`, `appointment_type` | Doctors carry a short `focus_text` that is embedded for matching, and a display-only `bio_text` that is never used for ranking |
| Availability | `availability_rule`, `availability_exception` | Rules are weekly hours in local clinic time; exceptions (leave, blocked time) are UTC ranges |
| Appointments | `appointment` | The only appointment table. A follow-up points at its parent; a reschedule links old and new rows |
| Requests | `intake`, `routing_decision`, `slot_offer` | The intake row is the whole workflow state. A routing decision records why a doctor was chosen (policy version, embedding model, per-specialty scores or classifier probabilities, doctor score components and reason codes, never symptom text). An offer is a saved proposal |
| Operations | `handoff_request`, `notification`, `audit_event` | The staff queue, the message outbox, and the append-only log |

## Guarantees enforced by the database

These are created by the migration (as raw SQL where the ORM cannot express them), and they are the last line of defence behind the application checks.

| Guarantee | How |
|-----------|-----|
| A doctor cannot have two overlapping confirmed appointments (including buffer time) | `no_doctor_overlap`: an exclusion constraint on `doctor_id` and `tstzrange(start_at, blocked_until)` where status is `confirmed` |
| A patient cannot have two overlapping confirmed appointments | `no_patient_overlap`: the same on `patient_id` and `tstzrange(start_at, end_at)` |
| The audit log cannot be edited | A trigger raises an exception on any UPDATE or DELETE of `audit_event` |
| At most one default specialty (General Medicine, set by the seed) | A partial unique index on `specialty.is_default` where true |
| Only known statuses and kinds | Check constraints (stored as text, not native enums, so they are easy to migrate) |
| A repeated request never creates a second appointment | A unique constraint on `appointment.idempotency_key` |
| An offer belongs to exactly one source | A check that exactly one of `intake_id` and `rescheduling_appointment_id` is set |

## Conventions (`base.py`)

- Every table uses a UUID primary key (generated in Python, with `gen_random_uuid()` as a database default) except the audit log, which uses a growing integer.
- Every instant is `timestamptz` in UTC. The `type_annotation_map` makes a plain `datetime` annotation mean "timezone-aware".
- Constraint and index names follow a naming convention, so migrations are deterministic.
- `in_list(column, values)` builds the SQL text of enum-like check constraints from the same tuples the code uses (for example `APPOINTMENT_STATUSES`).

## Sessions and transactions (`engine.py`, `session.py`)

```mermaid
flowchart TD
    A["Request arrives"] --> B["get_session opens a Session"]
    B --> C["Route and services run (flush, never commit)"]
    C --> D{"Route returned normally?"}
    D -- "yes" --> E["commit"]
    D -- "no" --> F["rollback and re-raise"]
    E --> G["close, then the response is sent"]
    F --> G
```

`get_engine()` and `get_session_factory()` are cached, so there is one connection pool per process (`pool_pre_ping` discards dead connections). `SessionDep` is the FastAPI dependency declared with `scope="function"`, which makes the commit happen before the response is sent: a failed commit therefore surfaces as an error page instead of a success page that silently lost data. Services receive the session as an argument and only `flush()`.

## Retrying conflicts (`retry.py`)

`@retry_transaction()` wraps a service method `(self, db, ...)`. Each attempt runs inside a savepoint; if PostgreSQL aborts it with a deadlock (SQLSTATE `40P01`) or serialization failure (`40001`), the savepoint is rolled back (taking any audit and notification rows with it) and the method runs again, up to three attempts with a small random pause. Domain errors such as "slot unavailable" are not retried, and neither are other database errors. The booking service uses it on every write. Doctor rows are always locked in sorted order, which makes deadlocks unlikely in the first place.

## Migrations (`alembic/`)

One baseline migration creates everything. It was generated from the models and then hand-edited to add what the ORM cannot describe: the three extensions (`btree_gist`, `citext`, `pgcrypto`), the circular foreign key between `intake` and `appointment` (created after both tables), the two exclusion constraints, and the audit trigger. `alembic/env.py` takes the URL from `Settings`, so the same `DATABASE_URL` drives the app, the migrations and the tests. Apply with `uv run alembic upgrade head`.

## Gotchas

- Run `alembic upgrade head` before `seed`. The test suite does this automatically on `clinic_agent_test` and truncates every table after each test.
- Embeddings are stored as `real[]` arrays on `doctor` and `specialty_exemplar` and loaded into memory by [matching](matching.md); there is no vector database.
- A fixture that inserts appointments directly (as tests do) bypasses booking rules but not the database constraints.

## Tests

`test_booking_edge.py` exercises the constraints under real concurrency and the audit trigger; `test_security.py` covers the retry decorator; every test migrates the real schema, so constraints and triggers are always exercised.
