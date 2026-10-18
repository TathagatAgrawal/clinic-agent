# staff: the reception dashboard, schedule and manual booking

Files: `staff/service.py`, `staff/routes.py`, templates `staff_home.html`, `staff_schedule.html`, `staff_appointment.html`, `staff_new_appointment.html`, `staff_reschedule.html`, `staff_patients.html`.

## In plain English

This is reception's working screen. It shows today's appointments at a glance, lets staff look through the schedule by day or date range and filter it, open any appointment to see the patient's contact details and the full history, and take action: mark the patient as arrived, completed or a no-show, cancel, or move the appointment to any doctor's free time. Staff can also book on a patient's behalf: find the patient, pick a doctor and visit type, click a free time.

Because staff see personal details, looking at a patient is recorded in the audit log, and overriding a patient-facing rule (booking inside the minimum lead time, cancelling inside the 12-hour window) needs a written reason that is recorded too.

## Pages

```mermaid
flowchart TD
    DB["Dashboard"] --> SC["Schedule with filters"]
    DB --> HQ["Handoff queue"]
    DB --> NA["New appointment wizard"]
    SC --> AD["Appointment details"]
    AD --> A1["Mark arrived, completed, no-show"]
    AD --> A2["Cancel with reason"]
    AD --> A3["Reschedule to any doctor's free time"]
    PS["Patient search"] --> NA
    HQ --> NA
```

| Route | Purpose |
|-------|---------|
| `GET /staff` | Today's appointments, counts by status, confirmed visits in the next 7 days, open handoff count |
| `GET /staff/schedule` | A day (the default) or date range. Filters: doctor, status, specialty, and "follow-ups only / not follow-ups". Shortcuts for today, tomorrow and the next 7 days |
| `GET /staff/appointments/{id}` | Patient and contact details, doctor and department, intake summary and safety flag, links to the parent, follow-ups and rescheduling chain, and the audit history |
| `POST .../cancel`, `.../status`, `.../reschedule` | The actions; each carries the appointment's `version` so a stale form is rejected |
| `GET/POST /staff/appointments/new` | The booking wizard |
| `GET /staff/patients?q=` | Search by name, phone or email |
| `GET /staff/patients/{id}` | The patient page: age, contact details, counts of completed, no-show and cancelled visits, open requests for help, and upcoming, past, cancelled and moved appointments. Viewing is audited (`patient.viewed`). Symptom text is not shown here |

## Manual booking wizard

```mermaid
flowchart TD
    A["1. Search for the patient (at least 2 characters, audited)"] --> B["Select the patient"]
    B --> C["2. Choose the doctor and appointment type"]
    C --> D["3. Click a free time (14 days, grouped by day, patient's clashes hidden)"]
    D --> E{"Tick 'include times inside the lead time'?"}
    E -- "yes" --> F["A reason is required and audited"]
    E -- "no" --> G["POST: book with the page's idempotency key"]
    F --> G
    G --> H["Redirect to the new appointment"]
```

Each rendering of the page includes a fresh idempotency key (`staff:<key>`), so a double click cannot create two bookings. The slot picker uses `slots_by_day`, which calls the same slot search as everything else, with the patient's id so their own clashing visits are hidden.

## What the service does (`service.py`)

Every function starts with an explicit staff check, in addition to the route's `StaffActor` dependency.

- **`query_schedule`**: appointments in the chosen clinic-local days (converted to a UTC range by `day_range_utc`), with patient, doctor and type loaded, optionally filtered, ordered by start, at most 500.
- **`dashboard`**: assembles today's list and the counts in one place.
- **`get_appointment_detail`**: loads everything the detail page needs and records `patient.viewed` for the patient (so reading contact details is traceable).
- **`search_patients`**: case-insensitive match on name, phone or email, at most 25 results, ordered by name; the audit event stores only the number of results, never the search text.
- **`slots_by_day`**: free slots for one doctor, grouped by clinic-local date; `include_soon` lifts the lead-time minimum (staff only) and `exclude_appointment_ids` is used when rescheduling.
- **Lookups**: `list_doctors`, `list_specialties`, `list_appointment_types`, `get_patient`.

Staff actions themselves (cancel, reschedule, status, check-in) are not implemented here: the routes call the [booking](booking.md) service, which applies the rules, the audit event and the patient notice.

## Rules to remember

- Marking `completed` or `no_show` is refused before the appointment starts.
- A reason is required for cancelling or rescheduling inside the patient's 12-hour window, and for booking inside the lead time.
- A stale form (someone else changed the appointment) shows a clear "changed by someone else" message.
- The patient's original words are not on these pages; they are behind an audited reveal on the handoff page (see [handoff](handoff.md)).

## Tests

`test_portal_staff_smoke.py` (booking, schedule, search, detail with audit history), `test_booking_edge.py` (staff reasons, overrides, stale versions, early completion), `test_authorization.py` (every staff route is closed to anonymous users and patients).
