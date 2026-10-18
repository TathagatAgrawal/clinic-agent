# admin: doctors, hours, time off and appointment types

Files: `admin/service.py`, `admin/routes.py`, templates `admin_home.html`, `admin_doctor.html`, `admin_doctor_new.html`, `admin_saved.html`, `_admin_profile_fields.html`.

## In plain English

This is where a clinic administrator sets up the clinic without touching files or commands. Under **Clinic setup** (visible only to admins, in the top menu) you can add a doctor, change their profile and departments, switch them off, set their weekly hours, block out leave or other time, and change how long each kind of visit lasts. Reception staff cannot open these pages.

Nothing here ever cancels or moves an appointment. When a change would leave booked patients stranded (new hours that exclude a booked visit, or leave that covers one), the page lists exactly those appointments with links, so a person can contact the patients and reschedule.

## Pages

| Route | Purpose |
|-------|---------|
| `GET /admin` | Doctors (active first) and appointment types |
| `GET/POST /admin/doctors/new`, `POST /admin/doctors` | Add a doctor |
| `GET/POST /admin/doctors/{id}` | Edit the profile, departments, languages and the active switch |
| `POST /admin/doctors/{id}/hours` | Replace the weekly hours |
| `POST /admin/doctors/{id}/time-off`, `POST /admin/time-off/{id}/delete` | Add or remove leave and blocked time |
| `POST /admin/appointment-types/{id}` | Change a type's name, length and gap after the visit |

## Rules worth knowing

- **Admin only.** The routes require the admin role and every service function checks it again.
- **What the doctor treats** is the text patients are matched against, so it must be at least 20 characters of plain language. When it changes, the stored embedding is cleared and the in-memory index is dropped, so the next match recomputes it. The biography is display-only. This index is per process; with several copies of the app, restart or wait for each to rebuild.
- **Weekly hours** are entered per weekday as `09:00-12:00, 14:00-17:00` in clinic time. Saving replaces all hours, starting today. Overlapping or reversed ranges are rejected. A new doctor has no hours, so no times are offered until they are set.
- **Time off** covers whole clinic-local days (first to last day inclusive), up to a year. Notes are shown to staff, so they must not contain patient details.
- **Deactivating** a doctor removes them from matching and manual booking; existing appointments stay.
- **Appointment types** change the length and gap for new bookings only.
- **Audit.** Each change records an `admin.*` event with ids, counts and flags, never free text.

## Not covered yet

Booking rules (lead time, horizon, cancellation cut-off) and routing thresholds are still edited in `config/`; routing changes should keep creating a new policy version. Specialties and their example phrases are also still seeded from `config/specialties.yaml`.

## Tests

`test_admin.py` covers the role check, creating a doctor and getting slots once hours exist, validation, re-embedding only on changed text, deactivation, reporting stranded appointments, time off, appointment-type changes and the pages end to end. `test_authorization.py` checks that only admins reach `/admin`.
