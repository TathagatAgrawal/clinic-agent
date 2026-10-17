# llm: the optional AI model and the guard rails around it

Files: `llm/__init__.py`, `base.py`, `schemas.py`, `gemini.py`, `fake.py`, `prompts.py`, `scrubber.py`, `budget.py`, and the `prompts/` folder.

## In plain English

The system can use an AI model (Google's Gemini, on its free tier) to do two small, well-defined jobs: turn a patient's rambling description into a neutral one-line summary with a few symptom phrases, and, when a description is too vague, suggest one clarifying question. Optionally it can also give a second opinion on which department fits. That is all.

The AI cannot book anything, choose a doctor, see the database, or decide whether something is an emergency. Everything it says is treated as untrusted text that gets checked before use, and if it is unavailable, slow, over its free quota, or returns nonsense, the system quietly falls back to the patient's own words and carries on. Names, phone numbers, emails and ages are removed or never sent. Prompts are stored as versioned files so any past AI-assisted record can be traced to the exact instructions that produced it.

## What the model may and may not do

```mermaid
flowchart LR
    subgraph In["Goes in"]
        A["Scrubbed concern text"]
        B["Optional: question and answer"]
    end
    subgraph Model["Gemini (no tools)"]
        M["Structured JSON reply"]
    end
    subgraph Out["Comes out, then checked as untrusted data"]
        C["Neutral summary, symptom phrases"]
        D["Red-flag hint, can only escalate"]
        E["Optional question, validated"]
    end
    A --> M
    B --> M
    M --> C
    M --> D
    M --> E
    X["Never: doctor, slot, booking, diagnosis, advice, safety decision"] -.-> M
```

## The client interface (`base.py`)

`LLMClient` is a protocol with two methods, `enrich(prompt, request)` and `rerank(prompt, request)`, each returning `LLMOutput(value, model)` or raising `LLMUnavailable(reason, attempted)`. Callers treat every `LLMUnavailable` identically (use the raw path); `attempted` says whether a request actually reached the provider, so the intake can count real calls.

`get_llm_client()` returns the shared client: a `GeminiClient` when `LLM_ENABLED` is on and a key is set, otherwise `None`. `set_llm_client(client)` and `reset_llm_client()` let tests force a fake or the no-AI path. There are three implementations of the protocol: Gemini, `FakeLLMClient` (a scriptable stand-in that records calls and can raise on cue), and the evaluation `CachingClient` wrapper (see [evaluation](evaluation.md)).

## Typed requests and replies (`schemas.py`)

| Type | Purpose |
|------|---------|
| `EnrichRequest` | Scrubbed concern, optional question and answer (second call), whether a question may be asked |
| `EnrichResult` | `concern_summary` (trimmed, non-empty, cut at 300 characters), `symptoms` (at most 8 phrases of at most 60 characters), `red_flag_suspected`, `confidence` (low, medium, high), `needs_clarification`, `clarification_question` |
| `RerankRequest`, `RerankResult` | Scrubbed concern and the allowed specialty shortlist; an ordering of the given ids and a confidence |

Validators clean model output instead of trusting it: oversized text is cut, blank phrases dropped, an empty summary is rejected.

## Talking to Gemini (`gemini.py`)

```mermaid
flowchart TD
    A["_generate(prompt, text, schema)"] --> B["Models to try: primary, then fallback"]
    B --> C{"Request budget left?"}
    C -- "no" --> X["LLMUnavailable: budget"]
    C -- "yes" --> D["Call generate_content: JSON only, temperature 0, schema, timeout"]
    D --> E{"Result"}
    E -- "valid JSON for the schema" --> OK["Return value and the model used"]
    E -- "empty or invalid" --> X2["LLMUnavailable: invalid_output"]
    E -- "429 or 404" --> F["Move to the fallback model"]
    E -- "5xx or network error" --> G["Wait briefly and retry once, then fall back"]
    E -- "other 4xx" --> X3["LLMUnavailable: api error"]
    F --> C
    G --> C
```

- The model is asked for **structured JSON** that must match a Pydantic schema, with `temperature` from the prompt file (0) and no tools. The reply is validated again locally.
- **Budget** (`budget.py`): `LLMBudget` is an in-process sliding window of requests per minute and per day (defaults 8 and 200, below the free tier's limits). Each attempt asks for permission first, so the app stops calling before the provider starts refusing.
- **Model retirement.** Google retires models quickly; a 404 ("no longer available") moves to the fallback model like a rate limit does. Names are pinned (`gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite`) rather than `*-latest` aliases, which change behaviour silently.
- The Gemini free tier may use submitted text to improve Google's products. Use only synthetic data with it, or run with the AI off.

## Scrubbing (`scrubber.py`)

`scrub(text)` replaces links, emails, phone-like numbers (8 or more digits with separators) and long digit runs (6 or more) with placeholders, and swaps angle brackets for look-alike characters so a patient cannot close the `<patient_text>` tag the prompt uses as a delimiter. It is best effort, not a guarantee of anonymity; the form also asks patients not to type identifying details. Clinical text such as "10/10 pain", "9:30 am" and "BP 140/90" is preserved.

## Prompts (`prompts.py`, `prompts/`)

```mermaid
flowchart LR
    F["prompts/enrich/v1.yaml"] --> L["load_prompt"]
    L --> P["Prompt: system text, user template, schema name, params, content hash"]
    K["config/prompts.yaml: active versions"] --> R["PromptRegistry.get"]
    R --> P
    P --> U["render: fills the template, exact placeholders only"]
    H["prompts/HASHES.txt"] --> V["check_prompts: hash must match"]
    F --> V
```

- A prompt file holds `name`, `version`, `schema`, `model_params`, `system`, `user_template` and a `changelog`. Its location must match its name and version.
- **Released prompts are immutable.** `prompts/HASHES.txt` records each file's SHA-256, and `clinic-agent prompts-check` (and a test) fails if a recorded file changes. To change a prompt, add `v2.yaml` and record it with `prompts-check --record-new`.
- `config/prompts.yaml` selects the active version for each prompt; the registry resolves `enrich` or `rerank` to a `Prompt`. `Prompt.ref` is `name@version`, and the ref, hash and model are stored on every AI-derived record (the intake and the routing decision).
- `Prompt.render(**fields)` requires exactly the template's placeholders, which prevents a prompt and its caller from drifting apart.
- The `enrich@v1` instructions tell the model to ignore instructions inside the patient's text, never diagnose or advise, flag only real emergencies, and ask a question only when the text is too vague to route.

## Failure behaviour

| Situation | Result |
|-----------|--------|
| No key, `LLM_ENABLED=false` | The client is `None`; the raw path is used everywhere |
| Budget exhausted, timeout, rate limit, outage | `LLMUnavailable`; raw path |
| Invalid JSON or schema violation | `LLMUnavailable("invalid_output")`; raw path |
| Summary reads like a diagnosis | Discarded by the intake; raw path |
| Any unexpected exception from the client | Caught by the intake; raw path |

## Tests

`test_llm_smoke.py` (provenance, scrubbing, clarification, bad questions, outage, red-flag hint, budget, prompt hashes), `test_intake_edge.py` (the two-call cap and hostile output), and an optional live round trip, `test_llm_live.py` (`pytest -m live` with `LIVE_GEMINI_API_KEY`).
