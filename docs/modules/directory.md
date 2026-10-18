# directory: doctor details for pickers, offers and the Our doctors page

Files: `directory/service.py`, `directory/routes.py`, template `doctors.html`, and the `doctor_label` helper in `web/templating.py`.

## In plain English

People choosing a doctor need to know what the doctor treats. This module supplies that information. Everywhere a doctor can be picked or named (the patient's preferred-doctor dropdown, the staff booking and reschedule pickers, the schedule, appointment lists and reschedule pages) the doctor now appears with their title and specialties, for example "Dr. Anita Rao, MBBS, MD – General Medicine". There is also an **Our doctors** page, in the menu for every signed-in user, with a card per active doctor: specialties, years of experience, languages and biography. A signed-in patient can press "Book with this doctor" to open the booking form with that doctor chosen as the preferred doctor. The homepage is not the doctors page, on purpose: the main way to book is to describe a concern so the safety checks and matching run.

## Pieces

- `doctor_labels(db)` builds the label for every doctor in one query. Templates call `doctor_label(doctor)`; the label map is loaded once per request, the first time it is needed, using the request's database session, so routes do not have to pass it in. Macros that use it must be imported `with context`.
- `active_cards(db)` lists active doctors, ordered by name, for the doctors page. Inactive doctors never appear.
- `language_names` (also a template filter) turns codes such as `hi` into names.
- Offer cards and the confirmation page also show experience, languages, the visit length, and the clinic address and phone; the appointment page shows the same for booked visits. The patient home page shows the next appointment, unread notices and the clinic's address, phone, hours and emergency number. These clinic details come from `address`, `phone` and `opening_hours` in `config/clinic.yaml`, which are placeholders to be replaced.

## Privacy

The page shows only what an administrator typed in the doctor profile. It contains no patient data and is visible only to signed-in users. Biographies are patient-facing, so they should be reviewed before launch.

## Tests

`test_directory.py` covers labels, language names, the patient dropdown, the doctors page with pre-selection, hiding inactive doctors, staff pickers and the patient home page. `test_authorization.py` checks that `/doctors` needs a login.
