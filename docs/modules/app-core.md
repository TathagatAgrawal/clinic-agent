# App core: startup, settings, configuration files, time and logging

Files: `main.py`, `config.py`, `clock.py`, `logging_config.py`, and the `config/` folder.

## In plain English

This is the part that starts the application and holds everything the rest of the code takes for granted. It reads two kinds of settings: environment settings such as the database address and secret keys (these differ between your laptop and a real server), and clinic settings such as how far ahead patients can book and how late they can cancel (these are clinic decisions, kept in readable YAML files you can review and version). It also decides what "now" and "today" mean (always UTC internally, shown in the clinic's own time zone) and sets up logging so that every line of a request can be tied together with one reference number.

If you want to change how the clinic behaves without touching code, you almost always edit a file in `config/`. If you want to run the app somewhere new, you change environment variables.

## Startup

```mermaid
flowchart TD
    A["uvicorn imports create_app"] --> B["Read settings (environment and .env)"]
    B --> C{"ENVIRONMENT is prod?"}
    C -- "yes" --> D["Refuse to start unless SESSION_SECRET is random and 32 or more characters"]
    C -- "no" --> E["Continue"]
    D --> E
    E --> F["Configure structlog: console in dev, JSON otherwise"]
    F --> G["Create FastAPI: global CSRF dependency, docs only in dev"]
    G --> H["Add middleware: request id, CSRF cookie, security headers"]
    H --> I["Mount /static, register error handlers"]
    I --> J["Include every router in ROUTERS"]
    J --> K["Log app.started"]
```

`create_app()` is a factory, so tests can build fresh apps and `uvicorn clinic_agent.main:create_app --factory` builds one for production. `ROUTERS` is a plain list of every route module; the authorization test walks it, so adding a route module without listing it there is the one way to bypass that test (a deliberate convention).

### Middleware order

Middleware added later wraps the earlier ones, like layers of an onion. The request passes through them from the outside in, and the response comes back out.

```mermaid
flowchart LR
    R["Request"] --> H["Security headers"]
    H --> C["CSRF cookie"]
    C --> I["Request id and access log"]
    I --> X["Exception handlers"]
    X --> F["Route"]
    F --> X
    X --> I
    I --> C
    C --> H
    H --> O["Response"]
```

## Settings (`config.py`)

`Settings` is a Pydantic settings object filled from environment variables (case-insensitive) and an optional `.env` file. `get_settings()` returns one cached instance for the whole process, so changing the environment requires a restart.

| Setting | Purpose | Default |
|---------|---------|---------|
| `database_url` | PostgreSQL connection string | `postgresql+psycopg://localhost/clinic_agent` |
| `session_secret` | Key for CSRF tokens | development-only value |
| `environment` | `dev`, `test` or `prod`; changes cookie flags, logging format, API docs and HSTS | `dev` |
| `clinic_timezone` | The clinic's IANA time zone | `Asia/Kolkata` |
| `gemini_api_key`, `llm_enabled` | Whether AI features are available (`llm_available` is true only if enabled and a key is set) | off |
| `llm_model`, `llm_fallback_model` | Pinned Gemini model names | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` |
| `llm_rpm_limit`, `llm_rpd_limit`, `llm_timeout_seconds` | Request budget and timeout | 8, 200, 15 |
| `embedding_model`, `embedding_cache_dir` | Local model used for matching (the department classifier, the similarity fallback and the doctor ranking all use it) and where it is cached | `BAAI/bge-base-en-v1.5`, `.cache/fastembed` |
| `config_dir`, `prompts_dir`, `routing_policy_file` | Where clinic YAML, prompts and the active routing policy live | `config/`, `prompts/`, `routing_policy.v5.yaml` |

`validate_for_environment(settings)` is the production safety check: with `environment=prod` the application refuses to start if the session secret is the development default or shorter than 32 characters.

## The configuration files (`config/`)

Each file is loaded once into a typed Pydantic model, so a typo or a missing field stops the app at startup instead of failing later.

| File | Model | What it controls |
|------|-------|------------------|
| `clinic.yaml` | `ClinicConfig` | Clinic name, emergency number, arrival text; slot grid (15 minutes), minimum lead time (2 hours), booking horizon (30 days), offer lifetime (30 minutes), number of offers (3); patient change cutoff (12 hours), upcoming appointment limit (5), follow-up window (90 days); intake limits and the "too vague" test; AI notice version; the appointment types (consultation 30 minutes, follow-up 15 minutes) |
| `routing_policy.v5.yaml` (active; `v1` to `v4` are kept for the record and for going back) | `RoutingPolicy` | Which router chooses the department (`router.kind`: the trained classifier, with its model file and probability threshold, or the example-phrase similarity router), the similarity thresholds used as fallback, doctor ranking weights, offer selection bonuses, and the re-rank switch. Versioned: change values by adding a new file, never by editing an old one. A classifier policy only works with the embedding model its classifier was trained with |
| `red_flags.v1.yaml` | read by the safety engine | Emergency rules and the clinic-approved guidance wording |
| `copy.yaml` | `CopyConfig` | Patient-facing text that is not clinical guidance: the AI notice, the fixed clarification question, the "no reminders yet" note |
| `prompts.yaml` | read by the prompt registry | Which version of each prompt is active |
| `specialties.yaml`, `doctors.seed.yaml` | read by `seed` | Synthetic reference data for development and demos |

The emergency number, time zone, specialties and wording in these files are placeholders to be confirmed with the real clinic.

## Time (`clock.py`)

- `utcnow()` returns the current instant as a timezone-aware UTC datetime. Every timestamp in the database and in service signatures is UTC.
- `clinic_tz()` returns the configured `ZoneInfo`. Conversion to clinic time happens only at the edges: when expanding weekly working hours into real instants (scheduling) and when formatting for display (templates).
- `age_years(dob, today)` gives fractional age, used by the safety rules and by matching. The age never leaves the process (it is not sent to the AI).

## Logging (`logging_config.py`)

Application code logs with structlog using stable event names (`booking.failed`, `llm.fallback`, `http.request`, and so on) plus keyword fields. Third-party libraries (uvicorn, SQLAlchemy) use the standard library; `configure_logging` routes both through the same formatter, so you get coloured console lines in development and one JSON object per line elsewhere. The request middleware binds a `request_id` into the logging context, which is why every log line for a request, and every audit event it caused, carries the same id. Logs never contain form text or symptoms.

## How it connects

Everything depends on this module; it depends on nothing else in the project. The web layer reads `Settings` for cookie flags, the database layer for the URL, the LLM layer for keys and budgets, and every service reads the policy models.

## Tests

`test_security.py` covers the production secret check; the smoke tests rely on `ENVIRONMENT=test` set by `tests/conftest.py`, which also points `DATABASE_URL` at the test database before any settings are read.
