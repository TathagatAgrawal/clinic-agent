# notifications: the outbox

Files: `notifications/outbox.py`, the `notification` table, and the notice list in [portal](portal.md).

## In plain English

When something changes for a patient (their appointment is booked, moved, cancelled, or marked completed), the system writes a short message into a "to deliver" table at the very moment the change is saved. In version 1 nothing is emailed or texted: the patient sees these messages inside the website, under "Notices", with a red badge in the header when there are new ones.

Writing the message in the same step as the change means a message can never be lost, and a problem delivering a message can never undo an appointment. When email or SMS is added later, a background worker will simply read the same table; no booking code needs to change.

## How it works

```mermaid
flowchart LR
    A["Booking service changes an appointment"] --> B["outbox.enqueue(...)"]
    B --> C["notification row: status pending, channel in_app"]
    C --> D["Committed with the change"]
    D --> E["Patient opens any page: unread badge counts pending rows"]
    E --> F["Patient opens Notices: rows are shown and marked delivered"]
    D -.-> G["Future: worker polls pending rows and sends email or SMS"]
```

`enqueue(db, patient_id=..., kind=..., appointment_id=..., payload=...)` adds one `Notification` and flushes. The booking service calls it for `booked`, `cancelled`, `rescheduled` and `status_changed`, and the payload carries only display data: the doctor's name, start and end times, and for some kinds the previous time or new status. It never contains symptoms.

| Field | Meaning |
|-------|---------|
| `kind` | `booked`, `cancelled`, `rescheduled` or `status_changed` |
| `channel` | `in_app` in v1 |
| `status` | `pending` (not yet seen), `delivered`, or `failed` (reserved for a future worker) |
| `attempts` | Delivery attempts, for a future worker |
| `payload` | JSON display data |
| `delivered_at` | When the patient saw it |

## How patients see them

- `get_optional_actor` counts the patient's pending rows on each request for the header badge.
- `portal.service.list_notices` loads the latest 100, turns each into a sentence in clinic time (for example "Your appointment with Dr. Rao on Wed 21 Oct 2026, 09:00 IST is confirmed."), and marks pending rows delivered.
- The booking confirmation screen also states plainly that no email or text reminders are sent yet.

## Design properties

- **Transactional.** The row is committed or rolled back with the booking. A rolled-back booking leaves no notice.
- **Independent of delivery.** Marking a notification `failed` does not touch the appointment (tested).
- **Idempotent for a future worker.** The row id is the natural idempotency key for sending.

## Not in v1

Email or SMS providers, reminders before an appointment, and retry logic. The columns for them (`attempts`, `failed`) already exist.

## Tests

`test_booking_edge.py` verifies one notification per booking, rollback with the booking, and independence from a failed delivery. `test_portal_staff_smoke.py` checks the notices page and badge.
