# audit: the record of who did what

Files: `audit/actions.py`, `audit/service.py`, and the `audit_event` table.

## In plain English

Whenever something important happens (someone signs in, a request is escalated, an appointment is booked, cancelled or overridden, a staff member opens a patient's details), the system writes a line in a logbook. The logbook can never be edited or erased, not even by the application itself, so it can be trusted when someone asks "who cancelled this, when, and why?".

There is one strict rule: the logbook records *that* something happened and *which records were involved*, never what a patient said about their health. Symptoms stay in the patient's own request, where access is controlled.

## How it works

```mermaid
flowchart LR
    A["Service method (book, cancel, escalate, view...)"] --> B["AuditService.record(db, actor, action, entity, ...)"]
    B --> C["Add an AuditEvent to the caller's session"]
    C --> D["Same transaction as the change"]
    D --> E{"Request succeeds?"}
    E -- "yes" --> F["Event is committed with the change"]
    E -- "no" --> G["Event is rolled back with the change"]
```

`AuditService.record(db, actor, action, entity_type, entity_id=None, *, reason=None, metadata=None)` creates one row and flushes it. Because it uses the caller's session, an audit event cannot exist without the change it describes, and a change cannot be committed without its event. A booking that is rolled back (for example because a later step failed) leaves no event behind; a test checks this.

Each event stores:

| Field | Meaning |
|-------|---------|
| `occurred_at` | Database time of the event |
| `actor_user_id`, `actor_role` | Who acted. Roles include `system` (CLI and background work) and `anonymous` (for example failed logins) |
| `action` | A name from `audit/actions.py`, such as `appointment.booked` |
| `entity_type`, `entity_id` | What it happened to (an appointment, a patient, an intake, a handoff...) |
| `reason` | Free-text reason where policy requires one: cancelling inside the cutoff, a lead-time override |
| `request_id` | The id bound by the request middleware, so an event can be matched to the log lines of the same request (`cli` for commands) |
| `metadata` | Small JSON with ids, rule ids, codes and counts only |

## What is recorded

| Group | Actions |
|-------|---------|
| Sign-in | `auth.login`, `auth.login_failed`, `auth.logout`, `auth.locked` |
| Accounts | `user.created`, `patient.registered`, `ai_notice.acknowledged` |
| Sensitive reads | `patient.viewed` (staff opening an appointment or handoff), `patient.searched` (result count only, never the query), `intake.wording_viewed` (staff revealing the patient's original words) |
| Requests | `intake.submitted`, `intake.clarified`, `intake.confirmed`, `safety.escalated` (with rule ids), `routing.decided`, `offer.created` |
| Appointments | `appointment.booked`, `appointment.cancelled`, `appointment.rescheduled`, `appointment.status_changed`, `appointment.override` |
| Staff work | `handoff.created`, `handoff.updated`, `admin.leave_added`, `admin.seeded` |
| AI | `llm.fallback` (defined; fallbacks are currently logged as `llm.fallback` log events) |

## Guarantees and rules

- **Append-only at the database level.** A trigger raises an exception for any UPDATE or DELETE of `audit_event` (see [db](db.md)). Tests prove both statements are refused.
- **No health information.** Metadata holds identifiers, safety rule ids, outcome codes and counts. A test runs full intake flows with distinctive symptom text and scans every audit row to prove the text never appears.
- **No foreign keys.** The log must survive even if the thing it refers to changes, so entity ids are plain values.
- **Staff views show the history.** The staff appointment page lists the events for that appointment, newest first.

## Adding a new audited action

Add a constant in `actions.py`, call `AuditService.record(...)` from the service method that performs the change (never from a route), pass identifiers and codes in `metadata`, and put free text only in `reason` when a person must justify an action.

## Tests

`test_booking_edge.py` checks that exactly one event and one notification are written per booking, that a rollback removes them, and that the table rejects edits. `test_security.py` checks the login, lockout and rate-limit events. `test_portal_staff_smoke.py` checks that booking events appear in the staff history.
