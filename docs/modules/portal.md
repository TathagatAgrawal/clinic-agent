# portal: the patient's own appointments and notices

Files: `portal/service.py`, `portal/routes.py`, templates `appointments.html`, `appointment_detail.html`, `appointment_cancel.html`, `reschedule_options.html`, `reschedule_confirm.html`, `notices.html`.

## In plain English

After a patient has booked, this is their "my appointments" area. They can see what is coming up and what has happened, read the details (doctor, department, arrival instructions, the cancellation policy), cancel, move an appointment to another time with the same doctor, start a follow-up from a completed visit, and read the messages the clinic has sent them. They can only ever see their own records: asking for someone else's gives "not found".

Changes follow the clinic's rule: free of fuss until 12 hours before the visit; after that the buttons disappear and the page explains that the clinic must be contacted.

## Pages

```mermaid
flowchart TD
    L["My appointments"] --> D["Appointment details"]
    D --> C1["Cancel: confirmation page showing the policy"]
    C1 --> C2["POST cancel with optional reason"]
    D --> R1["Reschedule: choose from saved offers"]
    R1 --> R2["Confirm the new time"]
    R2 --> R3["POST reschedule"]
    D --> F["Book a follow-up (completed visits within 90 days)"]
    F --> B["Booking form in follow-up mode"]
    N["Notices (with unread badge)"]
    C2 --> D
    R3 --> D
```

| Route | Purpose |
|-------|---------|
| `GET /appointments` | Lists in four groups |
| `GET /appointments/{id}` | Details; `?notice=booked\|cancelled\|rescheduled` shows a confirmation banner (with the "no email or text reminders yet" note) |
| `GET /appointments/{id}/cancel`, `POST` | Confirm, then cancel (the reason is optional) |
| `GET /appointments/{id}/reschedule` | Creates and shows reschedule offers |
| `GET /appointments/{id}/reschedule/{offer}`, `POST` | Review the old and new time and the policy, then move |
| `POST /appointments/{id}/followup` | Start a follow-up (or explain why that visit is not eligible) |
| `GET /notices` | The patient's messages |

## What the service computes (`service.py`)

- **`list_appointments`**: upcoming (confirmed and not yet ended, soonest first); past (completed, no-show, and confirmed visits that have already ended but were never marked); cancelled; rescheduled (replaced by a newer appointment, shown for history).
- **`get_appointment_detail`**: the appointment with the doctor's specialties, the visit it follows up (if any), follow-ups booked from it, and the rescheduling chain in both directions. It computes `can_change` (confirmed, not ended, and not past the 12-hour deadline) with a message to show either way, and `can_followup` (completed no more than 90 days ago).
- **`create_reschedule_offers`**: needs a confirmed, unfinished appointment outside the deadline. It searches the same doctor and appointment type across the whole booking horizon, ignoring the appointment being moved (so a move can sit next to its own slot) and skipping times that clash with the patient's other visits. It offers the earliest slot on each day that has availability, up to six days, never the time already held, and saves them as offers that expire in 30 minutes.
- **`get_reschedule_offer`**: loads a saved offer for the confirmation step and refuses it (`OfferExpired`) if it is not theirs, not for this appointment, used, superseded or expired.
- **`list_notices` / `describe_notice`**: turn outbox rows into sentences in clinic time and mark pending ones delivered (see [notifications](notifications.md)).

## The reschedule path

```mermaid
sequenceDiagram
    actor P as Patient
    participant R as portal routes
    participant S as portal service
    participant B as booking service
    P->>R: GET reschedule
    R->>S: create_reschedule_offers
    S-->>P: up to six times, same doctor
    P->>R: POST chosen offer
    R->>S: get_reschedule_offer
    R->>B: reschedule(new doctor, new time, key resched:appointment:offer)
    alt time lost, clash, or offer expired
        B-->>R: SlotUnavailable, PatientOverlap or OfferExpired
        R-->>P: redirect to fresh options with a message
    else moved
        B-->>R: new appointment
        R-->>P: redirect to it with a confirmation banner
    end
```

## Rules to remember

- Every query is filtered by the signed-in patient's id taken from the session, never from the request. A mismatch is reported as not found, not forbidden.
- The cancellation deadline is enforced by the [booking](booking.md) service; the portal only mirrors it to decide which buttons to show.
- Followups: ineligible visits redirect to the ordinary booking form with an explanation instead of failing.

## Tests

`test_portal_staff_smoke.py` (staff books, the patient sees it, moves it and cancels it), `test_followup_smoke.py` (eligibility, button visibility), `test_authorization.py` (another patient's appointments, requests, offers and notices return 404), `test_patient_conflicts_smoke.py` and `test_booking_edge.py` (policy boundaries).
