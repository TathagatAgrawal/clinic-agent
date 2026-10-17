# intake: from "I'd like to see a doctor" to a confirmed summary

Files: `intake/schemas.py`, `service.py`, `enrichment.py`, `clarification.py`, `errors.py`, `routes.py`, and the page templates `book_*.html`.

## In plain English

The intake is the conversation-in-a-form at the start of every booking. The patient writes in their own words why they want a visit, and picks a few optional details (how long it has been going on, how bad it feels, preferred days and times, a preferred doctor or language). The system then:

1. checks the words for emergencies,
2. creates a short, neutral summary of what was said (with the AI's help if it is available, otherwise using the patient's own words),
3. if the description is too vague to route, asks one extra question, which the patient may answer or skip,
4. lets the patient read, correct and confirm the summary, and
5. hands the confirmed request to [matching](matching.md), which comes back with real times to choose from.

The whole state of the request is stored in one database row (the *intake*), so refreshing the page, or coming back on another device, picks up exactly where the patient left off. At any step the patient can ask for a receptionist instead.

## The states of a request

```mermaid
stateDiagram-v2
    [*] --> needs_clarification: very short text
    [*] --> awaiting_confirm: clear text
    [*] --> escalated: red flag at submission
    needs_clarification --> awaiting_confirm: answered or skipped
    needs_clarification --> escalated: red flag in the answer
    awaiting_confirm --> offers_ready: confirmed, matching found openings
    awaiting_confirm --> escalated: red flag in the edited summary
    offers_ready --> offers_ready: different times, or offers refreshed
    offers_ready --> booked: an offer was confirmed
    offers_ready --> escalated: no openings, or patient asks for a person
    needs_clarification --> abandoned: idle 24 hours
    awaiting_confirm --> abandoned: idle 24 hours
    offers_ready --> abandoned: idle 24 hours
    needs_clarification --> superseded: a newer request
    awaiting_confirm --> superseded: a newer request
    offers_ready --> superseded: a newer request
    booked --> [*]
    escalated --> [*]
    abandoned --> [*]
    superseded --> [*]
```

(`confirmed` exists as a status for the instant between confirming the summary and matching finishing; in practice a confirmed request moves straight to `offers_ready` or `escalated` within the same request.) A patient has at most one live request: submitting a new form marks their other unfinished ones `superseded` and cancels their open offers.

## Submitting the form (`IntakeService.submit`)

```mermaid
flowchart TD
    A["Form posted"] --> B{"10 or more requests in the last hour?"}
    B -- "yes" --> X1["PolicyViolation: slow down"]
    B -- "no" --> C{"Current AI notice acknowledged?"}
    C -- "no" --> X2["IntakeError: please acknowledge the notice"]
    C -- "yes" --> D["Validate: length 10 to 1000, doctor exists and is active, language is offered, follow-up parent is eligible"]
    D --> E["Supersede the patient's other open requests"]
    E --> F["Safety check on the concern text"]
    F --> G{"Red flag?"}
    G -- "yes" --> H["Raw summary only, never sent to the AI"]
    G -- "no" --> I["enrich_or_raw: summary, symptoms, hint, question"]
    I --> J{"AI suspects an emergency?"}
    J -- "yes" --> K["Treat as review"]
    J -- "no" --> L["Decide whether to ask a question"]
    H --> M["Store the intake"]
    K --> M
    L --> M
    M --> N{"Red flag or hint?"}
    N -- "yes" --> O["Escalate: handoff, audit"]
    N -- "no" --> P["Status: needs_clarification or awaiting_confirm"]
```

The AI notice acknowledgement is stored on the patient (with the notice version and time) the first time, and asked again only when the notice text version changes. Follow-up requests must name a parent visit that belongs to the patient, is completed and is within 90 days.

### Summaries and symptoms (`enrichment.py`)

`enrich_or_raw(concern, ...)` returns an `Enrichment`: `summary`, `symptoms`, `source` (`llm` or `raw`), `confidence`, `red_flag_hint`, `needs_clarification`, `clarification_question`, and provenance (`llm_calls`, `prompt_ref`, `prompt_hash`, `model`).

- **With the AI available**: the scrubbed text goes to the model through [llm](llm.md). The summary must pass `summary_is_acceptable`, which rejects wording like "you probably have..." or "diagnosis"; if it fails, the raw path is used.
- **Raw path**: the summary is the patient's own words cut to 300 characters at a sentence or word boundary (`truncate_at_sentence`), and there are no symptom phrases. This path is also used for red-flag text, when the AI is off, over budget, slow, malformed or crashing; any exception from the model client is caught, so the AI can never break a request.
- On the raw path staff see the patient's own words as the summary; with the AI on they see the neutral rewrite.

### The clarification question (`clarification.py`)

At most one question is ever asked, and only for new visits (never for follow-ups). A question is asked when the AI says the text is too vague, or when the text is very short (25 characters or fewer, or four words or fewer), whether or not the AI is available.

The AI may propose the wording, but it is the one piece of patient-facing text a model writes, so `validate_question` accepts it only if it is a single sentence of at most 200 characters, ends with exactly one question mark, has at least three words, contains no links or email addresses, and contains no advice or diagnosis phrasing ("you should", "you may have", "sounds like", "take some...", "see a doctor" and similar). Otherwise the clinic's fixed question from `copy.yaml` is used. The patient may skip it.

### Answering, confirming, escalating

- `answer_clarification`: skipping (or an empty answer) moves on. A real answer is length-capped at 500, safety-checked, and used for a second AI call that is not allowed to ask another question. If that call fails after a good first pass, the first summary is kept and the answer is appended. A red flag in the answer escalates.
- `confirm_summary`: the patient's edits (summary up to 300 characters, up to 8 symptoms of 60 characters, duration, severity, time preferences, language, doctor) are validated, the safety engine runs over the summary and every symptom, and only then does the status become `confirmed` and matching run.
- `escalate`: records the safety result on the intake, sets `escalated`, creates a [handoff](handoff.md) (`urgent_flag`, `review_flag`, or `patient_requested`) and writes an audit event with rule ids only.
- `request_human`: lets the patient hand over at any unfinished step; repeating it is harmless.
- `abandon_idle`: used by the `purge` command.

## Pages and routes (`routes.py`, prefix `/book`)

| Route | Purpose |
|-------|---------|
| `GET /book` | The form. `?followup_of=<visit>` opens follow-up mode, `?from_intake=<id>` pre-fills it (for "edit my description") |
| `POST /book` | Submit; redirects to the request's page |
| `GET /book/{id}` | Shows the page for the current status: question, summary, offers, emergency or handoff message, or "closed". When booked it redirects to the appointment |
| `POST /book/{id}/clarify` | Answer or skip |
| `POST /book/{id}/confirm` | Confirm the edited summary and run matching |
| `POST /book/{id}/handoff` | Ask for a receptionist |
| `GET /book/{id}/offers/{offer}` | Review one offer with arrival instructions and the cancellation policy |
| `POST /book/{id}/offers/{offer}/book` | Confirm and book; on a lost slot or a clash, regenerate and show fresh options |
| `POST /book/{id}/more-times` | Replace the offers with different times from the whole 30-day horizon |

Every route loads the intake through `IntakeService.get`, which returns "not found" for another patient's request. Pages show only *live* offers (see [scheduling](scheduling.md)), refreshing them if none remain.

## Data and configuration

The `intake` row holds the patient's own words (`patient_wording`), the clarification question and answer, the structured choices, the neutral summary and symptoms, safety fields (`safety_disposition`, `safety_rule_ids`, `llm_red_flag_hint`) and AI provenance (`enrichment_source`, `enrichment_prompt`, `enrichment_prompt_hash`, `enrichment_model`, `llm_calls`). Limits come from `clinic.yaml` (`intake:` section) and the fixed question and AI notice from `copy.yaml`.

## Tests

`test_intake_smoke.py` (happy path, clarification, red-flag handoff), `test_intake_edge.py` (validation, invalid transitions, superseding, rate limit, idle abandonment, red flags at every step, the two-call cap, hostile model output, question validation, scrubbing), `test_llm_smoke.py` and `test_followup_smoke.py`.
