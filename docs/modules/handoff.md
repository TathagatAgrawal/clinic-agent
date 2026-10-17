# handoff: the queue for cases that need a person

Files: `handoff/service.py`, `handoff/routes.py`, templates `staff_handoffs.html` and `staff_handoff.html`, table `handoff_request`.

## In plain English

Automation should know its limits. Whenever the system decides a case is not safe or sensible to handle on its own (the patient described an emergency, the wording needs a human look, there are no openings, or the patient simply asked for a receptionist), it adds the case to a queue for staff instead of guessing. Reception sees the queue on their dashboard, picks up a case, calls the patient, and records what happened.

Each queue item shows who the patient is, how to reach them, why it was raised, and a short summary of their request. The patient's exact original words are hidden until a staff member deliberately clicks to reveal them, and that click is written to the audit log.

## Where handoffs come from

```mermaid
flowchart LR
    A["Safety: urgent wording"] --> Q["handoff_request"]
    B["Safety or AI hint: needs review"] --> Q
    C["Patient pressed 'talk to a receptionist'"] --> Q
    D["Matching: no openings for a new visit"] --> Q
    E["Matching: no openings for a follow-up"] --> Q
    Q --> S["Staff dashboard count and queue page"]
```

| Reason | Raised by | Meaning |
|--------|-----------|---------|
| `urgent_flag` | intake escalation | Emergency wording; the patient was shown emergency guidance |
| `review_flag` | intake escalation | Wording a person should check before any booking |
| `patient_requested` | intake | The patient asked for a receptionist |
| `no_slots` | matching | No suitable openings for a new visit |
| `followup_no_slots` | matching | No openings with anyone suitable for a follow-up |
| `low_confidence`, `other` | reserved | Defined for future use |

`create_handoff(db, actor, patient_id=, intake_id=, reason=)` reuses an already open request for the same intake and reason (so repeated clicks do not pile up) and writes a `handoff.created` audit event.

## Working a request

```mermaid
stateDiagram-v2
    [*] --> open: created
    open --> in_progress: start, or assign to me
    in_progress --> in_progress: assign to me
    open --> resolved: resolve with a note
    in_progress --> resolved: resolve with a note
    resolved --> open: reopen
```

`update_handoff(db, actor, id, action, note)` (staff only, row locked while it runs):

| Action | Rule |
|--------|------|
| `assign_me` | Allowed unless resolved; assigns to the staff member and marks `in_progress` |
| `start` | Only from `open` |
| `resolve` | Needs a non-empty outcome note; records the time, and assigns the resolver if nobody was assigned |
| `reopen` | Only from `resolved`; clears the resolution time |

Each change writes `handoff.updated` with the action.

## Pages (`routes.py`, prefix `/staff/handoffs`)

| Route | Purpose |
|-------|---------|
| `GET /staff/handoffs?status=open\|resolved\|all` | The queue. `open` (default) shows open and in-progress items oldest first, so the longest-waiting case is on top |
| `GET /staff/handoffs/{id}` | Details: patient, contact, reason, summary, symptoms, safety flag and rule ids, assignee, outcome note. Opening it records `patient.viewed` |
| `GET /staff/handoffs/{id}?wording=1` | Also shows the patient's original words and clarification answer, and records `intake.wording_viewed` |
| `POST /staff/handoffs/{id}` | Perform an action (`assign_me`, `start`, `resolve` with `note`, `reopen`) |

The detail page has a shortcut to book an appointment for that patient through the staff booking wizard (see [staff](staff.md)).

## Rules and limits

- Staff or admin only, enforced both by the route dependency and inside the service.
- With the AI off, the "summary" is the patient's own words, so staff see those words by default; with the AI on they see the neutral summary and the exact words stay behind the audited reveal.
- The dashboard on [staff](staff.md) shows the count of open and in-progress items.

## Tests

`test_intake_smoke.py` runs a red-flag request through to a staff member resolving it (a note is required, the wording reveal works). `test_intake_edge.py` checks the handoff reasons created at each escalation, idempotent `request_human`, and that nothing is matched or booked for escalated requests. `test_followup_smoke.py` checks the follow-up "no slots" handoff.
