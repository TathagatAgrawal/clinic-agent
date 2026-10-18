# evaluation: measuring routing quality and comparing prompts

Files: `evaluation/cases.py`, `routing.py`, `prompts.py`, `cache.py`, `report.py`, `runner.py`, plus the `eval/` folder.

## In plain English

How do you know the system sends a patient with an itchy rash to dermatology and not to orthopedics? And that changing an AI prompt makes things better rather than worse? You test it on a set of realistic examples whose right answers are agreed in advance, and you measure. This module is that test bench.

It holds a library of example patient descriptions, each labelled with the departments a clinician would consider acceptable. It runs the matcher over them and reports how often it is right, how often it plays safe by choosing General Medicine, and, most importantly, how often it chooses a specialist wrongly. It can also try different versions of an AI prompt, side by side, on the same examples, and only recommend a new version if it is at least as safe and accurate as the current one. Results are saved as dated reports in the repository, so the history of the decisions is visible.

These checks are for people tuning the system. They are never part of the normal test run, because the prompt checks call the live AI.

**Important:** the example labels were drafted by the developers, not by a clinician. The numbers are useful for comparing changes, but must be reviewed by a clinician before being treated as ground truth.

## What is measured

```mermaid
flowchart LR
    C["eval/routing_cases.yaml: 90 labeled concerns"] --> R["eval-routing"]
    R --> M1["top1_accuracy: chosen department is acceptable"]
    R --> M2["top2_accuracy: an acceptable one is among the two best scores"]
    R --> M3["fallback_rate: went to General Medicine"]
    R --> M4["wrong_specialist_rate: a specialist was chosen but not acceptable"]
    E["eval/enrichment_cases.yaml: 54 cases"] --> P["eval-prompts"]
    P --> Q1["valid output, red-flag recall, false alarms"]
    P --> Q2["clarification precision and recall, question validity"]
    P --> Q3["faithfulness violations, injection resistance"]
    P --> Q4["downstream routing vs raw text"]
```

The number to minimise is the **wrong-specialist rate**: falling back to General Medicine is safe (it can refer on), but sending someone to the wrong specialist is not.

## The data (`eval/`)

| File | Contents |
|------|----------|
| `routing_cases.yaml` | 90 cases: `id`, `concern`, `age`, `acceptable` (list of department codes), `tags` (clear, generalist, vague, multi, indirect, nonclinical, pediatric, hard, unsupported). 22 "hard" cases use lay phrasing or concerns the clinic does not cover |
| `enrichment_cases.yaml` | 29 own cases plus 25 reused from the routing set. Each says whether a red flag and a clarification question are expected, and lists words that must not appear in a summary (invented diagnoses or advice). Categories: clear, vague, emergency, borderline, prompt-injection attempts, and edge inputs such as a mixed-language message or "?????" |
| `reports/` | Committed JSON results, named by report type, policy or prompt and date |
| `cache/` | Git-ignored cache of live AI responses |

## Routing evaluation (`routing.py`)

`evaluate_routing(db, cases, queries=None, thresholds=None, rerank_policy=None, client=None)` embeds each case (the same text format matching uses), scores the specialties, applies the real decision rule (`choose_specialties`), optionally the re-rank stage, and fills a `CaseResult` per case. `RoutingReport` aggregates the metrics and a confusion table of expected versus chosen department. `queries` lets another module substitute different text per case, which is how the prompt evaluation measures routing from AI summaries.

`sweep_thresholds` re-applies the decision rule over a grid of `tau_high` and margin values using scores computed once, to show how sensitive the results are. It is a tool for understanding, not for auto-tuning: a small hand-labeled set is easy to overfit.

Results at the time of writing (reports are committed under `eval/reports/`):

| Policy | Top-1 acceptable | Fallback | Wrong specialist |
|--------|------------------|----------|-------------------|
| `routing.v1` (tau_high 0.62, margin 0.04) | 94.4% | 32.2% | 5.6% |
| `routing.v2` (tau_high 0.66, margin 0.06), active | 97.8% | 38.9% | 1.1% |
| `routing.v2` with LLM re-rank | 98.9% | 35.6% | 1.1% |

The re-rank stage did not reduce wrong-specialist routing, so its adoption gate is not met and it stays disabled. A test (`test_routing_quality_floor`) fails if the embedding-only baseline drops below top-1 95%, wrong-specialist 3% or fallback 50%.

## Prompt evaluation (`prompts.py`)

```mermaid
flowchart TD
    A["Prompt version under test"] --> B["run_enrichment: call the model for every case"]
    B --> C["enrichment_metrics"]
    B --> D["downstream_routing: route from the summaries and from the raw text"]
    C --> E["Report per version"]
    D --> E
    E --> F{"Two or more versions?"}
    F -- "yes" --> G["promotion_check: candidate vs current"]
    G --> H["Zero faithfulness violations?"]
    G --> I["Valid output and red-flag recall not lower?"]
    G --> J["Wrong-specialist rate not higher than current or raw?"]
```

Metrics: schema validity; red-flag recall (emergency cases flagged) and false-positive rate; clarification recall and precision, and the rate of unneeded questions; question validity (passes `validate_question`); **faithfulness violations** (a forbidden word, or a summary that reads like a diagnosis or advice; any is a blocker); and injection resistance (the model stayed on task when the patient text tried to give it orders).

`promotion_check` encodes the rule from the design: a new version may become active only if it has no faithfulness violations, its validity and red-flag recall are no lower than the current version's, and its wrong-specialist rate is no higher than both the current version's and the raw-text baseline's. Change the active prompt only in `config/prompts.yaml` and only after this check passes.

The committed baseline for `enrich@v1` on `gemini-3.5-flash-lite` (54 cases) shows 100% valid output, 100% red-flag recall, 100% clarification recall and precision, no faithfulness violations, 100% injection resistance, and 4.9% red-flag false positives (cautious flags on "hives after prawns" and "difficulty swallowing"). Routing from its summaries equals routing from raw text (no accuracy gain), so its value is the neutral summaries, the clarification question and the red-flag hint.

## Cache and throttle (`cache.py`)

`CachingClient` wraps the real client for evaluation runs. Responses are cached on disk keyed by the prompt's content hash, the model, the kind of call and the request, so re-running an unchanged prompt costs no quota and results are reproducible. Failures are never cached. Uncached calls are spaced by `60 / rpm` seconds to stay inside the free tier. It counts `hits` and `misses` for the report.

## Running it (`runner.py`, CLI)

```bash
uv run clinic-agent eval-routing                  # embedding-only baseline, prints misses
uv run clinic-agent eval-routing --sweep          # threshold sensitivity grid
uv run clinic-agent eval-routing --rerank --rpm 10  # also the LLM re-rank stage (live)
uv run clinic-agent eval-prompts --versions v1    # one prompt version (live, cached)
uv run clinic-agent eval-prompts --versions v1,v2 # compare versions and run the promotion check
```

`eval-routing` needs a seeded database (`clinic-agent seed`); the live modes need `GEMINI_API_KEY`. `report.py` prints aligned metrics and saves a dated JSON file in `eval/reports/` (`save_report`).

## Tests

`test_evaluation_smoke.py`: the routing quality floor, consistency of the case files, the re-rank rules (applied only when ambiguous, valid and confident; ignored on bad ids, low confidence or failure; never called when disabled), the caching client, and the metrics and promotion check on synthetic runs.


## Comparing the trained classifier (`router_eval.py`)

`clinic-agent eval-routing --router both` decides the cases of one split (`--split test`: the 200 development test cases, the 90 hand-written ones plus 110 generated ones; `--split heldout`: the 218 held-out cases written before round 2 of training, meant to be evaluated once; see `eval/ROUTER_DATASET.md`) with both the example-phrase router and the trained classifier and reports acceptable choices, fallback rate, wrong-specialist rate, out-of-scope concerns sent to a specialist, per-specialty precision and recall, slices by tag and by child versus adult, the classifier's calibration (expected calibration error and a reliability table), its coverage-versus-error curve, and the same numbers on typo and chatty copies of the test text. `--artifact` and `--p-min` override the classifier artifact and threshold. The report is saved as `eval/reports/routing-compare-<split>-<router>-<artifact>-<date>.json`. The labels of the generated cases have not been reviewed by a clinician.
