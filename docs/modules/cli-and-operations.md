# CLI and operations: the `clinic-agent` command, seeding and housekeeping

Files: `cli.py`, `seed.py`, `maintenance.py`.

## In plain English

This is the toolbox for the people who run the system rather than use it. From a terminal you can create staff accounts, load the clinic's doctors and working hours, block out a doctor's holiday, tidy up old records, and run the quality checks on the AI parts. Nothing here is visible to patients.

The two jobs worth understanding are **seeding** (setting up reference data safely, as often as you like) and **purging** (the housekeeping that keeps the database tidy and closes requests nobody finished).

## Commands

| Command | What it does |
|---------|--------------|
| `version` | Prints the application version |
| `create-user --role staff\|admin --email ...` | Asks for a password twice (nothing is echoed) and creates a staff or admin account |
| `seed` | Loads appointment types, specialties, doctors, hours and seeded leave from `config/`, computes embeddings, and in development creates demo accounts |
| `add-leave --doctor NAME --from DATE --to DATE [--note] [--kind]` | Blocks a doctor's time (whole days, in clinic time) and prints any appointments that now conflict |
| `purge` | Closes idle requests, expires old offers and deletes dead sessions |
| `prompts-check [--record-new]` | Validates prompt files against their recorded hashes |
| `train-router [--out PATH] [--embedding-model ID] [--seed N]` | Trains and packages the department classifier from the labeled cases in `eval/` (see [matching](matching.md)); writes the model files under `models/` |
| `eval-routing [--router similarity\|classifier\|both] [--split test\|heldout] ...`, `eval-prompts` | Run the evaluation harnesses, including the comparison of the classifier with the similarity router (see [evaluation](evaluation.md)) |

`cli.py` is a small registry: each command is a `Command(name, help, handler, configure)` record, `build_parser()` turns the list into argparse sub-commands, and `main()` dispatches to the handler, which returns the process exit code. Handlers open their own database session, bind `request_id="cli"` into the log context so audit events made by commands are recognisable, and commit once at the end.

## Seeding (`seed.py`)

```mermaid
flowchart TD
    A["seed_all"] --> B["Upsert appointment types from clinic.yaml"]
    B --> C["Upsert specialties from specialties.yaml"]
    C --> D["Sync each specialty's example phrases by text hash"]
    D --> E["Upsert doctors from doctors.seed.yaml"]
    E --> F["Replace each doctor's specialties, weekly hours and seeded leave"]
    F --> G{"compute_embeddings?"}
    G -- "yes (CLI)" --> H["Compute missing or outdated embeddings and reset the in-memory index"]
    G -- "no (tests)" --> I["Embeddings are computed lazily on first match"]
    H --> J{"environment is dev?"}
    I --> J
    J -- "yes" --> K["Create the demo patient and demo staff accounts if missing"]
    J -- "no" --> L["Done"]
    K --> L
```

Key properties:

- **Idempotent.** Rows are matched by a stable key (type code, specialty code, doctor display name), so running it twice changes nothing. Example phrases are compared by a SHA-256 of their text: unchanged phrases keep their stored embeddings, edited ones lose them, so only changed text is re-embedded.
- **Working hours** are recreated each time. They are stored as local wall-clock times with an `effective_from` date (the seeding day), and the rules are expanded into real instants later, with daylight saving handled in [scheduling](scheduling.md).
- **Seeded leave** is expressed relative to the seeding day (`starts_in_days`, `days`), so a demo doctor always has an upcoming holiday. Seeded leave notes start with `seed:`, which is how a re-seed knows which exceptions it owns and may replace; leave you add with `add-leave` is never touched.
- **Demo accounts** (`demo-patient@example.com`, `demo-staff@example.com`, password `demo-password-1`) exist only when `ENVIRONMENT=dev`. Never seed demo accounts against a real database.

Seeding is for first-time setup. Once the clinic maintains doctors in the admin screens (see [admin](admin.md)), do not re-run `seed` against that database: it matches doctors by name and overwrites their profile, specialties and weekly hours with the file's values.

The seed data is synthetic and must be replaced with the real clinic's doctors and specialty descriptions, reviewed by a clinician, before real use.

## Housekeeping (`maintenance.py`)

`purge(db, now)` performs three independent clean-ups in the caller's transaction and returns counts:

1. **Abandon idle requests.** Unfinished intakes (waiting for an answer, a confirmation or a choice) with no activity for 24 hours become `abandoned`. Finished and escalated ones are left alone.
2. **Expire offers.** Open offers past their expiry become `expired`. Offers that were booked or superseded keep their status.
3. **Delete dead sessions.** Sessions past their absolute lifetime, or idle longer than the longest role limit (8 hours), are deleted. Sessions that are merely idle for staff (30 minutes) are already refused when used; this just removes the rows.

It is safe to run repeatedly (a second run changes nothing), so schedule it with cron or a systemd timer, for example hourly: `uv run clinic-agent purge`.

## Failure modes

- `create-user` rejects weak passwords, duplicate emails and mismatched password entries with a message and exit code 1.
- `add-leave` refuses if the doctor name matches zero or several doctors, and it never cancels appointments: it lists conflicts so a person decides what to do.
- `seed` needs the migrations applied first (`alembic upgrade head`).

## Tests

`test_maintenance.py` builds stale intakes, offers and sessions, checks exactly which are touched, checks idempotence, and runs the `purge` command through `main()`. `test_booking_smoke.py` and the other smoke tests use `seed_all` to build their data.
