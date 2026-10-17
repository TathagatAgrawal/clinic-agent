# scheduling: which times are really free

Files: `scheduling/slots.py`, `conflicts.py`, `offers.py`, `policy.py`, `leave.py`.

## In plain English

A doctor's calendar is not a list of appointments: it is working hours, minus holidays, minus appointments already made. This module does that arithmetic and answers one question reliably: "which start times can I truly offer for this doctor and this kind of visit?" It also makes sure the answer respects the patient's own calendar (nobody is offered a time when they are already in another appointment), the clinic's rules (nothing sooner than two hours from now, nothing more than 30 days ahead), and daylight-saving changes.

It also holds the small pieces around that: the saved "offers" shown to a patient, the cancellation-deadline rule, and the tool for adding a doctor's holiday.

## Slot generation (`slots.py`)

`SlotService.find_slots(db, doctor_ids, appointment_type, window_start, window_end, now, *, enforce_lead, exclude_appointment_ids, patient_id)` returns `{doctor_id: [Slot, ...]}` where each `Slot` has `doctor_id`, `start_at`, `end_at` (the visit) and `blocked_until` (the visit plus the type's buffer).

```mermaid
flowchart TD
    A["Clamp the window: from now plus lead time up to now plus 30 days"] --> B["Load working-hour rules for the doctors"]
    B --> C["Load leave and blocked time, and confirmed appointments (their start to blocked_until)"]
    C --> D["Load the patient's own confirmed visits, if a patient is given"]
    D --> E["For each doctor and each clinic-local day in the window"]
    E --> F["For each rule matching the weekday and its effective dates"]
    F --> G["Convert local start and end to UTC (skip times that do not exist)"]
    G --> H["Subtract the doctor's busy intervals"]
    H --> I["For each free interval, step through 15-minute grid starts"]
    I --> J{"Fits the visit plus buffer, and no clash with the patient's visits?"}
    J -- "yes" --> K["Emit a Slot"]
    J -- "no" --> L["Skip"]
```

### An example day

A doctor works 09:00 to 13:00. There is a confirmed 30-minute visit at 10:00 and the clinic books in 15-minute steps:

```mermaid
gantt
    title One doctor, one morning (30 minute visits)
    dateFormat HH:mm
    axisFormat %H:%M
    section Calendar
    Working hours          :done, w, 09:00, 13:00
    Existing booking       :crit, b, 10:00, 10:30
    section Free time
    Free before booking    :active, f1, 09:00, 10:00
    Free after booking     :active, f2, 10:30, 13:00
    section Offerable starts
    Latest start before the booking :milestone, m1, 09:30, 0m
    Earliest start after the booking :milestone, m2, 10:30, 0m
    Latest start of the morning :milestone, m3, 12:30, 0m
```

The first free interval allows starts from 09:00 to 09:30 (a 30-minute visit starting at 09:45 would run into the booking); the second allows 10:30 to 12:30. A buffer after a visit simply makes the booked block longer, so the next start moves later.

### Rules that shape the result

- **Lead time and horizon.** With `enforce_lead=True` (patients) nothing earlier than `now + 120 minutes`; staff may pass `False` to book sooner, but never in the past. Nothing later than `now + horizon_days` (30).
- **Grid.** Starts are aligned to 15 minutes in clinic-local time (`_ceil_to_grid`).
- **Daylight saving.** Weekly rules are stored as local wall-clock times. `local_to_utc` converts a local date and time to a UTC instant: a time that does not exist (the hour skipped in spring) returns `None` and that block is skipped; an ambiguous time (the repeated hour in autumn) resolves to its first occurrence. On a 23-hour day there are no slots in the missing hour; on a 25-hour day the repeated hour produces separate slots at different instants.
- **Buffers.** The doctor is blocked until `end + buffer`, but the patient only needs the visit interval.
- **Look-ahead.** Busy intervals are loaded a block-length beyond the window, so a slot near the edge still sees an appointment just after it.
- **Exclusions.** `exclude_appointment_ids` hides specific appointments from both calendars: used when rescheduling so a visit can move next to, or over, its own old slot.
- **Only confirmed appointments block time.** Cancelled, completed, no-show and rescheduled ones do not.

`is_bookable(db, doctor_id, type, start_at, now, ...)` re-runs the same search for one start time (a one-second window) and checks the exact start appears. The booking service uses it to recheck a slot inside the booking transaction, so the answer cannot go stale between "offered" and "confirmed".

The pure helpers `merge_intervals` and `subtract_intervals` do the interval maths and are covered by property-based tests.

## The patient's own calendar (`conflicts.py`)

A patient cannot be in two places at once. `patient_visit_intervals` loads the patient's confirmed visit intervals in a window, `overlaps` tests a half-open interval against them, and `patient_has_conflict` wraps both. The definition (`[start, end)` of the visit, without any doctor buffer) is deliberately identical to the database constraint `no_patient_overlap`, so a time that passes this check can never be rejected by the database for this reason, except in a race. A slot that ends exactly when another visit starts does not clash.

## Offers (`offers.py`)

An offer is a saved proposal: doctor, appointment type, start time, a plain-language reason, a rank and an expiry (30 minutes). Saving offers means the client later sends only an offer id, never a free-form time, so a tampered request cannot book something that was not offered. An offer is **not a reservation**; availability is checked again at confirmation.

- `persist_offers(...)` marks earlier open offers for the same source as `superseded`, then stores the new ones ranked from 1. Exactly one source must be given: an intake (a new booking) or a rescheduling appointment.
- `live_offers(db, patient_id, intake_id, now)` returns offers that are still usable: open, unexpired, and clash-free with any visit the patient has gained since (for example from a second browser tab or a booking by reception). Pages show only live offers, and [matching](matching.md) regenerates when none are left.

## Cancellation policy (`policy.py`)

`patient_change_deadline(start, policy)` is `start - 12 hours`; `within_patient_cutoff(start, now, policy)` is true when `now` is *after* the deadline (exactly 12 hours before is still allowed). `cutoff_message(policy)` produces the sentence shown before a patient confirms a change. The [booking](booking.md) service enforces it; the portal uses it to decide whether to show the buttons.

## Leave (`leave.py`)

`add_leave(db, actor, doctor_id=, start_at=, end_at=, kind=, note=)` locks the doctor's row (so it serialises with concurrent bookings), inserts an `availability_exception`, writes an audit event, and returns the confirmed appointments that overlap the new block. It never cancels them: reception decides what to do. It is used by the `add-leave` command.

## Where it is used

[matching](matching.md) calls `find_slots` for the shortlisted doctors; [portal](portal.md) and [staff](staff.md) call it for reschedule options and the slot pickers; [booking](booking.md) calls `is_bookable` and relies on `policy`.

## Tests

`test_scheduling_edge.py`: property tests for the interval helpers, both daylight-saving days in `America/New_York`, lead time, grid, horizon, leave, buffers and `is_bookable`. `test_patient_conflicts_smoke.py`: clashing times are never offered and stale offers recover. `test_booking_smoke.py` covers the end-to-end search.
