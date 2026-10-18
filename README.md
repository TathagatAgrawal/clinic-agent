# AI Clinic Scheduler

A clinic appointment scheduler for a general clinic. Signed-in patients describe why they want a visit in a short form, get up to three real appointment options with a suitable doctor, and book one; reception staff manage the schedule from a dashboard. AI assists with intake and routing (summaries, an optional clarification question, and a small trained classifier that suggests a department from the concern, with example-phrase similarity as a fallback) but never diagnoses, never chooses a clinical outcome, and never writes to the database: deterministic code owns safety checks, availability and booking. The whole flow works with the LLM switched off.

How the code works, module by module (each with a plain-English summary and diagrams), is explained in [docs/](docs/README.md). The design lives in [design/](design/): the [project spec](design/2026-10-17-clinic-agent-project-spec.md) (requirements), the [high-level design](design/2026-10-17-clinic-agent-hld.md), the [low-level design](design/2026-10-17-clinic-agent-lld.md) (schemas, algorithms, interfaces) and the [task list](design/2026-10-17-clinic-agent-v1-tasks.md).

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/) (uv installs the right Python and manages the virtual environment).
- PostgreSQL 16, with the extensions `btree_gist`, `citext` and `pgcrypto` (all ship with PostgreSQL).
- Optional: a free Gemini API key from Google AI Studio to enable the LLM features.
- Internet access on the first start, to download the local embedding model (`BAAI/bge-base-en-v1.5`, cached under `.cache/fastembed`). Patient text is embedded locally and never sent to an API for matching.

## Quick start

On macOS with Homebrew:

```bash
brew install postgresql@16
brew services start postgresql@16
export PATH="/opt/homebrew/opt/postgresql@16/bin:$PATH"   # the client tools are keg-only
createdb clinic_agent
createdb clinic_agent_test

cp .env.example .env            # then edit SESSION_SECRET (any long random string)
uv sync                         # creates .venv and installs dependencies
uv run alembic upgrade head     # creates the tables, constraints and triggers
uv run clinic-agent seed        # synthetic doctors, hours and specialties, plus demo accounts (dev only)
uv run uvicorn clinic_agent.main:create_app --factory --reload
```

Open http://127.0.0.1:8000. The seed command creates `demo-patient@example.com` and `demo-staff@example.com`, both with the password `demo-password-1` (development only). Create your own staff account with `uv run clinic-agent create-user --role staff --email you@example.com`.

Start and stop the database with `brew services start postgresql@16` and `brew services stop postgresql@16`.

## Enabling the LLM

Put a key in `.env` and restart:

```
GEMINI_API_KEY=your-key
```

The startup log line `app.started` shows `llm_available=True` when it is on. Defaults are `LLM_MODEL=gemini-3.5-flash-lite` and `LLM_FALLBACK_MODEL=gemini-3.1-flash-lite`; Google retires models quickly, so if calls fail with a 404 list the models your key can use and pick current ones. The free tier may use submitted text to improve Google's products, so use only synthetic data with it. Without a key, or with `LLM_ENABLED=false`, the patient's own words are used as the summary and everything else works the same.

## Commands

| Command | Purpose |
|---------|---------|
| `uv run clinic-agent seed` | Load specialties, doctors, hours and (in dev) demo accounts; safe to repeat |
| `uv run clinic-agent create-user --role staff\|admin --email ...` | Create a staff or admin account |
| `uv run clinic-agent add-leave --doctor rao --from 2026-10-26 --to 2026-10-27` | Block a doctor's time and list conflicting appointments |
| `uv run clinic-agent purge` | Close idle intakes, expire stale offers, delete dead sessions (run it periodically) |
| `uv run clinic-agent prompts-check [--record-new]` | Validate prompt files against their recorded hashes |
| `uv run clinic-agent eval-routing [--sweep] [--rerank] [--router similarity\|classifier\|both] [--split test\|heldout]` | Evaluate specialty routing on the labeled cases; `--router` compares the trained classifier with the similarity router on the chosen split |
| `uv run clinic-agent train-router [--out PATH] [--embedding-model ID]` | Train and calibrate the specialty classifier (default artifact `models/routing_classifier.v1.*`; the active one is `v3`, trained with `--embedding-model BAAI/bge-base-en-v1.5`) |
| `uv run clinic-agent eval-prompts --versions v1,v2` | Compare prompt versions on the labeled cases (live LLM, cached and throttled) |

## Tests and checks

```bash
uv run pytest                  # 169 tests, about 20 seconds; needs the clinic_agent_test database
uv run pytest -m live          # optional: real Gemini call (needs LIVE_GEMINI_API_KEY)
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

The tests create the schema in `clinic_agent_test` through the real Alembic migrations and empty it after each test. They cover slot generation (including daylight-saving days and property tests), concurrent bookings, reschedule atomicity, cancellation policy boundaries, authorization for every route and role, cross-patient isolation, the red-flag corpus, the LLM boundary with hostile model output, CSRF, lockout and rate limits, and audit and outbox transactionality.

## Evaluation

`eval/routing_cases.yaml` and `eval/enrichment_cases.yaml` hold labeled cases; reports are written to `eval/reports/` and committed. The labels were drafted by the developer and must be reviewed by a clinician before the numbers are treated as ground truth. Prompt files in `prompts/` are immutable once released: to change a prompt add a new version file, evaluate it with `eval-prompts`, and only then point `config/prompts.yaml` at it. Routing thresholds live in versioned files (`config/routing_policy.v*.yaml`, selected by `ROUTING_POLICY_FILE`). Since policy v5 the default router is a trained, calibrated classifier on the bge-base embedding (`models/routing_classifier.v3.*`); if its model file is missing or incompatible, a similarity router with thresholds re-tuned for bge-base runs automatically. `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` with `ROUTING_POLICY_FILE=routing_policy.v2.yaml` restores the original behavior. The first start downloads the bge-base model. See [the experiment report](docs/reports/trained-specialty-router.md) and `eval/ROUTER_DATASET.md`.

## Specialty routing

A small trained classifier chooses the department: it reads the concern's embedding and the patient's age band and gives a probability for each department and for "out of scope" (a specialty this clinic does not have). A specialist is offered only when it is the most probable class and its probability clears a threshold chosen by cross-validation; otherwise the patient is offered General Medicine. The model is trained on synthetic, clinician-unreviewed cases in `eval/` with `uv run clinic-agent train-router` and stored under `models/`. How it works is explained in [docs/modules/matching.md](docs/modules/matching.md); how it was built and compared with the older similarity method, including the datasets, training curves and hyperparameter study, is in [docs/reports/trained-specialty-router.md](docs/reports/trained-specialty-router.md).

## Configuration

Environment variables (or `.env`):

| Variable | Meaning | Default |
|----------|---------|---------|
| `DATABASE_URL` | SQLAlchemy URL of the PostgreSQL database | `postgresql+psycopg://localhost/clinic_agent` |
| `SESSION_SECRET` | Secret for CSRF tokens; in production it must be random and at least 32 characters or the app refuses to start | dev-only default |
| `ENVIRONMENT` | `dev`, `test` or `prod` (cookie flags, log format, API docs, HSTS) | `dev` |
| `CLINIC_TIMEZONE` | IANA time zone for scheduling and display | `Asia/Kolkata` |
| `GEMINI_API_KEY`, `LLM_ENABLED` | Turn the LLM features on or off | off |
| `LLM_MODEL`, `LLM_FALLBACK_MODEL` | Pinned model names | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` |
| `LLM_RPM_LIMIT`, `LLM_RPD_LIMIT`, `LLM_TIMEOUT_SECONDS` | Request budget and timeout | 8, 200, 15 |
| `EMBEDDING_MODEL` | Local embedding model for matching (the classifier of the active routing policy must have been trained with the same model, otherwise the similarity fallback runs) | `BAAI/bge-base-en-v1.5` |
| `ROUTING_POLICY_FILE` | Active routing policy in `config/` (`routing_policy.v5.yaml` uses the bge-base classifier; `v4` the bge-small classifier (needs `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`); `v2` the original hand-tuned similarity thresholds (bge-small)) | `routing_policy.v5.yaml` |

Clinic data and policies are YAML files in `config/`: `clinic.yaml` (scheduling rules, booking and cancellation policy, appointment types), `specialties.yaml` and `doctors.seed.yaml` (synthetic reference data), `red_flags.v1.yaml` (emergency rules and guidance wording), `copy.yaml` and `prompts.yaml`. The emergency number, time zone, specialties and wording are placeholders to be confirmed with the clinic.

## Project layout

```
src/clinic_agent/
  auth/ audit/        accounts, sessions, roles; append-only audit log
  scheduling/         slot generation, patient and doctor calendars, leave, offers
  booking/            the only writer of appointments (book, cancel, reschedule, status)
  safety/             deterministic red-flag rules (never uses the LLM)
  intake/             the request workflow: form, clarification, summary, escalation
  llm/                provider-agnostic client, Gemini, prompts, scrubber, budget
  matching/           embeddings, the trained department classifier, similarity fallback, doctor scoring, offer selection, optional re-rank
  training/           dataset checks, augmentation, training and metrics for the department classifier
  handoff/            the staff queue for cases that need a person
  portal/ staff/      patient and staff pages
  admin/              administrator screens (doctors, hours, time off, appointment types)
  evaluation/         routing and prompt evaluation harnesses
  web/                templates, middleware, CSRF, rate limiting, error pages
config/ prompts/ eval/ models/ alembic/ tests/ design/ docs/
```

## Security and privacy notes

Implemented: Argon2id passwords, opaque server-side sessions replaced at every login, an HMAC-bound CSRF token on every state-changing request, account lockout and rate limits, a strict content security policy and other hardening headers, server-enforced roles with 404 (not 403) for other patients' records, an append-only audit log that never contains symptom text, scrubbing of identifiers before text reaches an LLM, and generic error pages that carry a request id.

Known gaps for v1: no multi-factor authentication for staff, no email or phone verification, no email or SMS notifications (patients see in-app notices only), no column-level encryption, in-memory rate limiting (per process), and the red-flag list and routing labels still need clinical review. The free Gemini tier is for development and synthetic data only. Behind a reverse proxy, run uvicorn with `--proxy-headers` so rate limiting sees real client addresses, and serve over HTTPS.
