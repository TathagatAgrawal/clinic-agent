# matching: choosing a department, a doctor and three real times

Files: `matching/embeddings.py`, `index.py`, `specialty.py`, `ranker.py`, `selector.py`, `rerank.py`, `service.py`, and `config/routing_policy.v*.yaml`.

## In plain English

Once a patient has confirmed what is wrong in their own words, this module works out who should see them and when. It does this in the order a sensible receptionist would:

1. **Which department fits?** It compares the patient's description with a short list of example phrases for each department ("itchy rash" for dermatology, "knee pain when walking" for orthopedics...), using a small language model that runs on the clinic's own server. It sends a specialist only when one is clearly the best fit; when unsure it picks General Medicine, which is the normal first stop and can refer on.
2. **Which doctor?** Among the doctors in that department it prefers the one the patient asked for (or their previous doctor for a follow-up), then the best fit by their short profile, the earliest opening and the lighter workload. Years of experience play no part.
3. **Which times?** It looks at their real calendars and the patient's own calendar and offers up to three genuinely different times, spread over different days, no more than two with the same doctor.
4. **Why?** Every run writes a record of the scores and reasons (never the symptoms), so a choice can always be explained.

If nothing is available at all, it does not guess: the request goes to reception.

## The pipeline

```mermaid
flowchart TD
    A["Confirmed intake"] --> B["Build query text: summary plus symptoms"]
    B --> C["Embed the text locally"]
    C --> D["Score every specialty against its example phrases"]
    D --> E["Gate: a specialist only if clearly better than General Medicine"]
    E --> F{"Re-rank enabled and result ambiguous?"}
    F -- "yes" --> G["Ask the LLM to order the shortlist, with strict validation"]
    F -- "no" --> H
    G --> H{"Follow-up?"}
    H -- "yes" --> I["Use the previous doctor's departments"]
    H -- "no" --> J["Use the chosen department"]
    I --> K["Pool: active in-person doctors in those departments, plus a requested doctor"]
    J --> K
    K --> L["Find free slots: 14 days, widen to 30 if fewer than 3, skip shown ones, skip the patient's clashes"]
    L --> M["Rank doctors with slots by weighted score"]
    M --> N["Select up to 3 diverse slots"]
    N --> O{"Any slot?"}
    O -- "no" --> P["Escalate with a handoff: no_slots or followup_no_slots"]
    O -- "yes" --> Q["Save routing decision and offers, status offers_ready"]
```

## Step 1: embeddings and the index (`embeddings.py`, `index.py`)

`FastEmbedder` loads `BAAI/bge-small-en-v1.5` lazily through `fastembed` (ONNX, CPU, cached under `.cache/fastembed`). Patient text never leaves the server for matching. Documents (example phrases, doctor profiles) are embedded as they are; the patient's query is prefixed with the model's retrieval instruction. All vectors are unit length, so similarity is a dot product.

Vectors live in the database (`real[]` on `specialty_exemplar` and `doctor`). `ensure_embeddings` computes any that are missing or whose model or text hash changed; `build_index` loads them into NumPy arrays; `get_index` caches the result for the process; `invalidate_index` forgets it (after seeding). A few hundred small vectors need no vector database.

## Step 2: choosing the department (`specialty.py`)

For each specialty the score is the **mean of its top-2 phrase similarities** (more robust than comparing against one blurry description), plus a 0.05 boost when the patient's age is in the specialty's preferred range (paediatrics for under 18). A specialty is *eligible* only if the age is within its minimum and maximum age.

```mermaid
flowchart TD
    A["Eligible specialties with boosted scores"] --> B["Best non-default specialist"]
    B --> C{"Score at least 0.66, and at least 0.06 above General Medicine?"}
    C -- "yes" --> D["Choose it, plus any other within 0.02, up to 2: outcome matched"]
    C -- "no" --> E{"Best specialist below 0.45, or none?"}
    E -- "yes" --> F["General Medicine, reason LOW_CONFIDENCE_DEFAULT"]
    E -- "no" --> G["General Medicine, reason GENERALIST_PREFERRED"]
```

These thresholds are the active policy (`routing_policy.v2.yaml`). They were tuned against the labeled cases in `eval/` (the v1 policy sent concerns the clinic does not cover to a specialist on a single body-part word). Cosine scores from a small embedding model are compressed (unrelated phrases already score about 0.5), so numbers must be calibrated on data, never assumed. See [evaluation](evaluation.md). If embeddings are unavailable, the service logs the failure, adds the reason `MATCHING_UNAVAILABLE`, and routes to General Medicine.

### Optional re-rank (`rerank.py`)

Disabled by default (`rerank.enabled: false`). When on, and only when the result is ambiguous (the top two are within a margin, or the best specialist's score lies between the low and high thresholds), the LLM is asked to order a shortlist of at most four *eligible* specialties by code. Any answer with an unknown or repeated code, or lower confidence than required, is ignored; failures change nothing. If applied, the outcome is `matched_reranked`. Both rankings, the model and the prompt version are stored on the routing decision. It is adopted only if the evaluation shows fewer wrong-specialist routings without more fallbacks; at present it does not, so it stays off.

## Step 3: ranking doctors (`ranker.py`)

For each doctor with at least one free slot:

```
score = 0.35 * specialty_fit + 0.25 * profile_fit + 0.25 * earliness + 0.10 * light_workload + 0.05 * language
```

| Component | Meaning |
|-----------|---------|
| specialty fit | The doctor's best matching selected specialty score |
| profile fit | Similarity between the concern and the doctor's `focus_text`, rescaled across the pool so small differences count |
| earliness | 1 minus the hours until their first slot over the horizon |
| light workload | 1 minus their booked minutes in the next 7 days over the busiest doctor's |
| language | 1 if the patient's preferred language is spoken, else 0 |

A requested doctor (or, for a follow-up, the previous doctor) gets a large bonus so they sort first, but only if eligible and with openings; otherwise the reason `PREFERRED_DOCTOR_NO_SLOTS` is recorded and the rest of the pool is used. Seniority, experience and popularity are never used.

## Step 4: choosing three times (`selector.py`)

Candidates come from the top four doctors. Each slot scores `doctor_score + 0.2 if it fits the patient's day/time preferences + 0.1 * earliness`. Slots are then chosen greedily in three passes, each relaxing a constraint only if too few were found:

1. a **new day** for every offer and at most **two per doctor**,
2. allow the same day,
3. allow more than two per doctor (so a department with one doctor can still show three times).

Offers from one doctor are always at least 120 minutes apart. The result is shown in chronological order. Preference matching understands days of the week, morning (before 12:00), afternoon (before 17:00) and evening, and optional date bounds; slots that miss the patient's preferences are used only to fill the gaps and are labelled.

## Step 5: the record and the offers (`service.py`)

`MatchingService.match(db, actor, intake, ...)` stores a `routing_decision` (policy version, embedding model, every specialty's raw and boosted score, every doctor's score components, reason codes, outcome, re-rank details, the patient's age *band* only), then calls `persist_offers` to save the offers with a plain-language reason such as "The doctor you asked for. Earliest opening." and an expiry of 30 minutes. The intake becomes `offers_ready`, or `escalated` with a handoff when there is nothing to offer.

- `more_times` repeats the search over the whole 30-day horizon, excluding times already shown.
- `refresh_if_expired` regenerates when no live offer remains (expired, used, or now clashing with the patient's own calendar).
- `build_query_text(summary, symptoms)` builds the embedded text and is shared with the evaluation harness so both measure the same thing.

## Configuration

Thresholds, weights, bonuses and the re-rank switch are in `config/routing_policy.v2.yaml` (selected by `ROUTING_POLICY_FILE`). The number of offers, their separation, the search windows and the offer lifetime are in `clinic.yaml`. Change thresholds by adding a new policy file, so recorded decisions still say which policy produced them.

## Tests

`test_booking_flow_smoke.py` (an orthopedic concern routes to the orthopedic surgeon; booking; a slot lost to a rival; different times), `test_followup_smoke.py`, `test_patient_conflicts_smoke.py`, `test_evaluation_smoke.py` (the routing quality floor and the re-rank rules), and the 90-case routing evaluation described in [evaluation](evaluation.md).


## The trained classifier router (default since routing policy v5)

Files: `matching/classifier.py`, `training/` (dataset checks, augmentation, training, metrics), `models/routing_classifier.v{1,2,3}.{npz,json}`, `config/routing_policy.v{3,4,5}.yaml`.

### In plain English

Instead of only comparing the patient's words with example phrases, the default router lets a small trained model choose the department. The model reads the same text embedding plus the patient's age band and outputs a probability for each of six classes: the five departments and "out of scope" (a concern whose specialty this clinic does not have). A specialist is chosen only if it is the most probable class, the patient is old enough or young enough for it, and its probability is at least `p_min`. Everything else goes to General Medicine, with the reason recorded. If the model file is missing or does not match the configuration, the system quietly uses the example-phrase router instead and adds the reason code `CLASSIFIER_UNAVAILABLE`.

The router is selected by the routing policy file (`ROUTING_POLICY_FILE`): `routing_policy.v5.yaml` (the default) uses the classifier `models/routing_classifier.v3` on the bge-base embedding (`EMBEDDING_MODEL` default); `routing_policy.v4.yaml` uses the bge-small classifier `v2`; `routing_policy.v3.yaml` the first, smaller classifier `v1`; `routing_policy.v2.yaml` example phrases and hand-set thresholds (bge-small). A policy's classifier is only used if it was trained with the configured embedding model; otherwise the similarity router runs with that policy's thresholds (v5: re-tuned for bge-base). The experiments that compared them, and why v4 became the default, are in [docs/reports/trained-specialty-router.md](../reports/trained-specialty-router.md).

### Details

- Model: multinomial logistic regression on the query embedding (768 numbers with bge-base) plus five age-band features (773 inputs, six outputs). Weights are stored as numpy arrays and a JSON file with the embedding model name, class list, data hashes, calibration, metrics and recommended policy values; loading never runs code.
- `choose_specialties_classifier` returns the same `SpecialtyDecision` as the similarity router. Reason codes: `MATCHES_SPECIALTY`, `GENERALIST_PREFERRED`, `LOW_CONFIDENCE_DEFAULT`, `OUT_OF_SCOPE`.
- The routing decision record stores the per-class probabilities (including `out_of_scope`) and never the symptom text. The LLM re-rank stage does not run with the classifier.
- Training uses typo and chatty-text copies of every case (three rows per case). Train with `uv run clinic-agent train-router --out models/routing_classifier.v2`; compare with `uv run clinic-agent eval-routing --router both --split heldout --classifier-policy routing_policy.v4.yaml`. The dataset is described in `eval/ROUTER_DATASET.md`.
