# booking: the one place appointments change

Files: `booking/service.py`, `booking/errors.py`.

## In plain English

Every appointment in the system is created, moved, cancelled or marked complete by this one module, and nowhere else. That is deliberate: all the rules that protect patients and doctors (no double bookings, the 12-hour change deadline, the five-upcoming-visits limit, "a follow-up needs a recent completed visit", a reason for every staff override) live in one place and are applied every time, whether the request comes from a patient, from reception or from a script.

Each operation is "all or nothing". It checks the rules, takes a lock on the doctor so nobody else can book at the same moment, writes the change, records the audit event and queues the patient's notice, and only then lets the transaction commit. If anything fails, nothing is left half done. Pressing a button twice, or two people trying for the same slot, is handled safely.

## Operations

| Method | Who | What it does |
|--------|-----|--------------|
| `book` | patient (self), staff | Create an appointment from a free slot, an accepted offer, or a staff choice |
| `cancel` | patient (own), staff | Cancel a confirmed appointment |
| `reschedule` | patient (own), staff | Move to another slot atomically, linking old and new |
| `set_status` | staff | Mark `completed` or `no_show` (not before the start time) |
| `check_in` | staff | Record the patient's arrival |
| `validate_followup_parent` | used by intake | Check an earlier visit is the patient's, completed, and within 90 days |

All five write methods are wrapped by `@retry_transaction()` (see [db](db.md)).

## Booking, step by step

```mermaid
flowchart TD
    A["book(actor, patient, doctor, type, start, idempotency_key, ...)"] --> B{"Key already used?"}
    B -- "same request" --> R["Return the existing appointment"]
    B -- "different request" --> X1["IdempotencyConflict"]
    B -- "no" --> C{"Allowed? patient only for self"}
    C -- "no" --> X2["NotAuthorized"]
    C -- "yes" --> D["Lock the doctor row FOR UPDATE"]
    D --> E{"Key used while we waited?"}
    E -- "yes" --> R
    E -- "no" --> F{"Doctor active?"}
    F -- "no" --> X3["SlotUnavailable"]
    F -- "yes" --> G{"Offer given? open, unexpired, same doctor and time"}
    G -- "no" --> X4["OfferExpired"]
    G -- "ok" --> H{"In the future and bookable now?"}
    H -- "no" --> X3
    H -- "yes" --> I{"Patient under the upcoming-visit limit? Valid follow-up parent?"}
    I -- "no" --> X5["PolicyViolation"]
    I -- "yes" --> J["Insert inside a savepoint"]
    J --> K{"Database exclusion constraint"}
    K -- "doctor overlap" --> X3
    K -- "patient overlap" --> X6["PatientOverlap"]
    K -- "ok" --> L["Mark offer booked, intake booked, write audit event and notification"]
    L --> M["Return the appointment (the request commits it)"]
```

Notes on the important steps:

- **Idempotency.** Every booking carries a key (for a patient choosing an offer it is `offer:<offer id>`; for staff a per-page key). A repeated or double-clicked request returns the original appointment. The key is checked once before taking the lock and **again after**, because a concurrent identical request may have committed while this one waited; a test fails without that second check.
- **The lock.** `SELECT ... FOR UPDATE` on the doctor row serialises bookings (and leave changes) for that doctor, so the availability recheck cannot be invalidated by someone else committing in between.
- **The database is the final judge.** Even if the recheck were wrong, the exclusion constraints reject an overlap, and the code maps the violation to `SlotUnavailable` or `PatientOverlap`.
- **Staff overrides.** Staff can book inside the minimum lead time only with a written `override_reason`, which is also audited as `appointment.override`.

## Rescheduling is atomic

```mermaid
sequenceDiagram
    participant S as booking.reschedule
    participant DB as PostgreSQL
    S->>DB: lock the old appointment and both doctors (sorted order)
    S->>S: recheck the new slot while ignoring the old appointment
    S->>DB: SAVEPOINT
    S->>DB: old appointment becomes rescheduled
    S->>DB: insert the new confirmed appointment (rescheduled_from set)
    S->>DB: link old to new (rescheduled_to)
    alt exclusion constraint violated
        S->>DB: ROLLBACK TO SAVEPOINT
        Note over S,DB: the original stays confirmed, nothing was written
        S-->>S: raise SlotUnavailable or PatientOverlap
    else success
        S->>DB: audit event and notification
    end
```

The old row has to be released before the new one is inserted, because moving to an adjacent or overlapping time with the same doctor or patient would otherwise clash with itself; the savepoint makes that safe. Follow-up links and the intake link are carried over to the new appointment.

## Status lifecycle

```mermaid
stateDiagram-v2
    [*] --> confirmed: booked
    confirmed --> cancelled: patient before the cutoff, or staff
    confirmed --> rescheduled: moved (replaced by a new confirmed row)
    confirmed --> completed: staff, not before the start
    confirmed --> no_show: staff, not before the start
    cancelled --> [*]
    rescheduled --> [*]
    completed --> [*]
    no_show --> [*]
```

Terminal statuses never change again (`InvalidTransition`). "Arrived" is not a status but a `checked_in_at` timestamp.

## Policies enforced here

| Rule | Behaviour |
|------|-----------|
| Change deadline | A patient may cancel or reschedule until exactly 12 hours before the start; later attempts raise `PolicyViolation("cutoff")` |
| Staff inside the deadline | Allowed only with a reason (`reason_required` otherwise); the override is audited |
| Upcoming limit | A patient may hold at most 5 upcoming confirmed appointments (`too_many_appointments`); staff are exempt |
| Follow-ups | The parent must be the patient's, `completed`, and started no more than 90 days ago (`invalid_parent`) |
| Completion | Not before the start time (`too_early`) |
| Optimistic concurrency | Staff forms carry the appointment `version`; a stale form raises `ConcurrentModification` |

## Errors

Every error is a `BookingError` whose message is safe to show to a person; the web layer turns them into pages.

| Error | Meaning | Page status |
|-------|---------|-------------|
| `SlotUnavailable` | The time is gone, or the doctor is unavailable | 409 |
| `PatientOverlap` | The patient has another visit at that time | 409 |
| `OfferExpired` | The offer is used, superseded, expired or not theirs | 409 |
| `PolicyViolation(code)` | A rule blocked the action (the `code` says which) | 400 |
| `InvalidTransition` | The appointment is not in a state that allows this | 409 |
| `IdempotencyConflict`, `ConcurrentModification` | Reused key; stale form | 409 |
| `NotFound` | Missing, or belongs to another patient (they cannot tell which) | 404 |
| `NotAuthorized` | The role may not do this | 403 |

The patient booking and reschedule routes catch `SlotUnavailable`, `OfferExpired` and `PatientOverlap` to show fresh options instead of an error page.

## Tests

`test_booking_smoke.py` is the happy path. `test_booking_edge.py` runs eight patients racing for one slot (exactly one wins), duplicate submissions racing with one key, one patient racing two doctors, a failed reschedule leaving the original untouched, the cutoff at exactly 12 hours and one minute either side, staff reasons, the five-visit limit, the 90-day window, stale versions, terminal states, and audit and outbox rollback.
