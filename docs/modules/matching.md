# matching: choosing a department, a doctor and three real times

Files: `matching/embeddings.py`, `index.py`, `classifier.py`, `specialty.py`, `ranker.py`, `selector.py`, `rerank.py`, `service.py`, the training code in `training/`, the trained models in `models/`, and `config/routing_policy.v*.yaml`.

## In plain English

Once a patient has confirmed what is wrong in their own words, this module works out who should see them and when. It does this in the order a sensible receptionist would:

1. **Which department fits?** A small **trained model** reads the patient's description (turned into numbers by a language model that runs on the clinic's own server) together with their age band, and gives a probability for each department. It sends a specialist only when that specialist is clearly the most probable choice and the model is confident enough; when unsure, or when the concern belongs to a specialty this clinic does not have, it picks General Medicine, which is the normal first stop and can refer on. If the trained model cannot be used, the module falls back to the older method: comparing the description with a short list of example phrases for each department ("itchy rash" for dermatology...) and applying hand-set thresholds.
2. **Which doctor?** Among the doctors in that department it prefers the one the patient asked for (or their previous doctor for a follow-up), then the best fit by their short profile, the earliest opening and the lighter workload. Years of experience play no part.
3. **Which times?** It looks at their real calendars and the patient's own calendar and offers up to three genuinely different times, spread over different days, no more than two with the same doctor.
4. **Why?** Every run writes a record of the scores and reasons (never the symptoms), so a choice can always be explained.

If nothing is available at all, it does not guess: the request goes to reception.

## The pipeline

```mermaid
flowchart TD
    A["Confirmed intake"] --> B["Build query text: summary plus symptoms"]
    B --> C["Embed the text locally (bge-base)"]
    C --> R{"Routing policy router, and is its model file usable?"}
    R -- "classifier, usable" --> D1["Trained classifier: probability of each department plus out of scope"]
    D1 --> E1["Gate: a specialist only if eligible, the most probable class and above p_min"]
    R -- "similarity, or classifier unusable" --> D2["Score every specialty against its example phrases"]
    D2 --> E2["Gate: a specialist only if clearly better than General Medicine"]
    E2 --> F{"Re-rank enabled and result ambiguous?"}
    F -- "yes" --> G["Ask the LLM to order the shortlist, with strict validation"]
    F -- "no" --> H
    G --> H
    E1 --> H{"Follow-up?"}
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

`FastEmbedder` loads the configured model (`EMBEDDING_MODEL`, default `BAAI/bge-base-en-v1.5`, 768 numbers per text) lazily through `fastembed` (ONNX, CPU, cached under `.cache/fastembed`, about 8 ms per query). Patient text never leaves the server for matching. Documents (example phrases, doctor profiles) are embedded as they are; the patient's query is prefixed with the model's retrieval instruction. All vectors are unit length, so similarity is a dot product. The model also feeds the doctor ranking and the similarity fallback, so one setting changes all of them; a trained classifier is only usable with the embedding model it was trained with.

Vectors live in the database (`real[]` on `specialty_exemplar` and `doctor`). `ensure_embeddings` computes any that are missing or whose model or text hash changed (so changing `EMBEDDING_MODEL` re-embeds everything on the next start); `build_index` loads them into NumPy arrays; `get_index` caches the result for the process; `invalidate_index` forgets it (after seeding). A few hundred small vectors need no vector database.

## Step 2: choosing the department

Which router runs is set by the routing policy file (`ROUTING_POLICY_FILE`, see Configuration). Both routers return the same `SpecialtyDecision` (the chosen specialties, an outcome and reason codes), so everything after this step is identical.

### 2a. The trained classifier (default, `classifier.py`)

The classifier is a multinomial logistic regression (a single linear layer followed by a softmax) trained offline on labeled patient concerns. Its input is the query embedding (768 numbers) plus five age-band features (under 2, 2 to 11, 12 to 17, 18 to 64, 65 and over); its output is a probability for each of six classes: the five departments and `out_of_scope`, a concern whose specialty this clinic does not have (dental, eye, pregnancy, mental health, memory, neurology, urology, administrative requests...).

```mermaid
flowchart TD
    A["Class probabilities"] --> B["Best eligible specialist"]
    B --> C{"Most probable of all six classes, and probability at least p_min?"}
    C -- "yes" --> D["Choose it, plus a runner-up within 0.05, up to 2: outcome matched"]
    C -- "no" --> E{"out_of_scope the most probable?"}
    E -- "yes" --> F["General Medicine, reason OUT_OF_SCOPE"]
    E -- "no" --> G{"General Medicine at least as probable as the best specialist?"}
    G -- "yes" --> H["General Medicine, reason GENERALIST_PREFERRED"]
    G -- "no" --> I["General Medicine, reason LOW_CONFIDENCE_DEFAULT"]
```

- **Eligibility stays a hard rule outside the model:** an adult can never be routed to pediatrics, whatever the probabilities say. The default policy uses `p_min = 0.76`.
- **Trained and checked as a probability:** the loss is cross-entropy with an L2 penalty (`C = 8`), so the probabilities are honest (expected calibration error about 0.015 in cross-validation); no extra calibration step is needed.
- **Artifacts:** the weights are plain numpy arrays (`models/routing_classifier.v3.npz`) and a JSON file with the embedding model name, class list, data hashes, calibration, metrics and the recommended `p_min`. Loading never runs code. `get_router_model` verifies that the artifact's embedding model matches the configured one and that every clinic specialty has a class; otherwise it returns nothing and a warning is logged.
- **Fallback:** if the classifier cannot be used for any reason (file missing or malformed, embedding model changed, error while scoring), the similarity router below runs with the policy's thresholds and the reason `CLASSIFIER_UNAVAILABLE` is added.
- **Training:** `uv run clinic-agent train-router --out models/routing_classifier.v3 --embedding-model BAAI/bge-base-en-v1.5` trains on the training and validation cases in `eval/` (each case plus a typo copy and a chatty-text copy, three rows per case), chooses `C`, the age weight, the calibration and `p_min` by family-grouped cross-validation, and writes the artifact. Never overwrite a released artifact; add a new version and a new policy file.
- **Recorded:** the routing decision stores the probability of every class (including `out_of_scope`) in `specialty_scores`, never the symptom text. The LLM re-rank stage does not run with the classifier.

### 2b. The similarity router (fallback, `specialty.py`)

For each specialty the score is the **mean of its top-2 phrase similarities** (more robust than comparing against one blurry description), plus a 0.05 boost when the patient's age is in the specialty's preferred range (pediatrics for under 18). A specialty is *eligible* only if the age is within its minimum and maximum age.

```mermaid
flowchart TD
    A["Eligible specialties with boosted scores"] --> B["Best non-default specialist"]
    B --> C{"Score at least tau_high, and at least the margin above General Medicine?"}
    C -- "yes" --> D["Choose it, plus any other within 0.02, up to 2: outcome matched"]
    C -- "no" --> E{"Best specialist below tau_low, or none?"}
    E -- "yes" --> F["General Medicine, reason LOW_CONFIDENCE_DEFAULT"]
    E -- "no" --> G["General Medicine, reason GENERALIST_PREFERRED"]
```

The thresholds depend on the embedding model, because different models produce differently scaled similarities: the original v2 values (`tau_high` 0.66, margin 0.06) were tuned for bge-small, and with bge-base they would send 84% of patients to General Medicine. Policy v5 therefore carries thresholds re-tuned for bge-base (`tau_high` 0.57, margin 0.12, chosen on the training and validation cases as the smallest fallback with at most 1% wrong specialists); they are noticeably more conservative than the classifier. Cosine scores from a small embedding model are compressed (unrelated phrases already score about 0.5), so numbers must be calibrated on data, never assumed. See [evaluation](evaluation.md). If embeddings are unavailable entirely, the service logs the failure, adds the reason `MATCHING_UNAVAILABLE`, and routes to General Medicine.

### Optional re-rank (`rerank.py`)

Disabled by default (`rerank.enabled: false`) and only available with the similarity router. When on, and only when the result is ambiguous (the top two are within a margin, or the best specialist's score lies between the low and high thresholds), the LLM is asked to order a shortlist of at most four *eligible* specialties by code. Any answer with an unknown or repeated code, or lower confidence than required, is ignored; failures change nothing. If applied, the outcome is `matched_reranked`. Both rankings, the model and the prompt version are stored on the routing decision. It is adopted only if the evaluation shows fewer wrong-specialist routings without more fallbacks; at present it does not, so it stays off.

## Step 3: ranking doctors (`ranker.py`)

For each doctor with at least one free slot (the same for both routers):

```
score = 0.35 * specialty_fit + 0.25 * profile_fit + 0.25 * earliness + 0.10 * light_workload + 0.05 * language
```

| Component | Meaning |
|-----------|---------|
| specialty fit | The doctor's best matching selected specialty score: the class probability with the classifier, the boosted similarity with the similarity router |
| profile fit | Similarity between the concern and the doctor's `focus_text`, rescaled across the pool so small differences count |
| earliness | 1 minus the hours until their first slot over the horizon |
| light workload | 1 minus their booked minutes in the next 7 days over the busiest doctor's |
| language | 1 if the patient's preferred language is spoken, else 0 |

A requested doctor (or, for a follow-up, the previous doctor) gets a large bonus so they sort first, but only if eligible and with openings; otherwise the reason `PREFERRED_DOCTOR_NO_SLOTS` is recorded and the rest of the pool is used. Seniority, experience and popularity are never used.

The two embedding-dependent components make up 60% of the weight, and the weights are hand-set and not yet validated against clinician-labeled doctor matches. The rescaling of profile fit turns any gap in a small pool into a full 0.25 swing (in a pool of two doctors, a similarity gap of 0.005 counts as much as 0.1), so near-ties are decided by noise; the effect of the embedding change on this ranking is analyzed in section 4.11 of [the experiment report](../reports/trained-specialty-router.md).

## Step 4: choosing three times (`selector.py`)

Candidates come from the top four doctors. Each slot scores `doctor_score + 0.2 if it fits the patient's day/time preferences + 0.1 * earliness`. Slots are then chosen greedily in three passes, each relaxing a constraint only if too few were found:

1. a **new day** for every offer and at most **two per doctor**,
2. allow the same day,
3. allow more than two per doctor (so a department with one doctor can still show three times).

Offers from one doctor are always at least 120 minutes apart. The result is shown in chronological order. Preference matching understands days of the week, morning (before 12:00), afternoon (before 17:00) and evening, and optional date bounds; slots that miss the patient's preferences are used only to fill the gaps and are labelled.

## Step 5: the record and the offers (`service.py`)

`MatchingService.match(db, actor, intake, ...)` stores a `routing_decision` (policy version, embedding model, every specialty's raw and boosted score, or with the classifier its class probabilities including `out_of_scope`, every doctor's score components, reason codes, outcome, re-rank details, the patient's age *band* only), then calls `persist_offers` to save the offers with a plain-language reason such as "The doctor you asked for. Earliest opening." and an expiry of 30 minutes. The intake becomes `offers_ready`, or `escalated` with a handoff when there is nothing to offer.

- `more_times` repeats the search over the whole 30-day horizon, excluding times already shown.
- `refresh_if_expired` regenerates when no live offer remains (expired, used, or now clashing with the patient's own calendar).
- `build_query_text(summary, symptoms)` builds the embedded text and is shared with the evaluation harness so both measure the same thing.

## Configuration

The routing policy file selects the router and holds the thresholds, weights, bonuses and the re-rank switch; it is chosen by `ROUTING_POLICY_FILE` (default `routing_policy.v5.yaml`) and the embedding model by `EMBEDDING_MODEL` (default `BAAI/bge-base-en-v1.5`).

| Policy | Router | Needs `EMBEDDING_MODEL` |
|--------|--------|-------------------------|
| `routing_policy.v5.yaml` (default) | Classifier `models/routing_classifier.v3`, `p_min` 0.76; similarity fallback with bge-base thresholds | `BAAI/bge-base-en-v1.5` |
| `routing_policy.v4.yaml` | Classifier `models/routing_classifier.v2`, `p_min` 0.81; fallback with v2 thresholds | `BAAI/bge-small-en-v1.5` |
| `routing_policy.v3.yaml` | The first classifier `models/routing_classifier.v1`, `p_min` 0.73 | `BAAI/bge-small-en-v1.5` |
| `routing_policy.v2.yaml` | Similarity router only, hand-tuned thresholds | `BAAI/bge-small-en-v1.5` |

A policy whose classifier does not match the configured embedding model falls back to its similarity thresholds, with the reason `CLASSIFIER_UNAVAILABLE`. The number of offers, their separation, the search windows and the offer lifetime are in `clinic.yaml`. Change thresholds or the model by adding a new policy file and artifact, so recorded decisions still say which policy produced them. To go back to the original behavior, set `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` and `ROUTING_POLICY_FILE=routing_policy.v2.yaml`. The experiments that led to the current default are in [docs/reports/trained-specialty-router.md](../reports/trained-specialty-router.md), and the dataset is described in `eval/ROUTER_DATASET.md`.

## Tests

`test_booking_flow_smoke.py` (an orthopedic concern routes to the orthopedic surgeon; booking; a slot lost to a rival; different times), `test_followup_smoke.py`, `test_patient_conflicts_smoke.py`, `test_evaluation_smoke.py` (the quality floors of the similarity fallback and of the original router, and the re-rank rules), `test_router_classifier.py` (the classifier decision rule, age eligibility, artifact loading and incompatibility, fallback to the similarity router, that no symptom text is stored, dataset validity and training reproducibility), and the routing evaluations described in [evaluation](evaluation.md).
