# Router dataset

Cases for training, tuning and testing the trained specialty router (issue #39). Every case is synthetic: no real patient text was used.

| Split | File | Cases | Purpose |
|-------|------|-------|---------|
| train | `routing_train.yaml` | 1,196 (round 1: 603) | fit the classifier |
| val | `routing_val.yaml` | 324 (round 1: 209) | training data of the final model; train-only sanity check |
| test (development) | `routing_cases.yaml` (90 hand-written by the developer) plus `routing_test.yaml` (110 generated) | 200 | the round 1 test set; used while developing, so no longer a clean test |
| heldout | `routing_heldout.yaml` | 218 | written before round 2 training, never used for training or tuning; evaluated once for the adoption decision |

Total: 1,938 cases. Training and validation together contain 1,520 cases from 925 scenario families; training uses each case plus a typo copy and a chatty copy (4,560 rows).

Load a split with `clinic_agent.evaluation.cases.load_split`. Validate the dataset (labels, ids, family isolation, near-duplicates) with `clinic_agent.training.dataset.validate`.

## Fields

- `label`: the training class, one of `general_medicine`, `pediatrics`, `dermatology`, `ent`, `orthopedics`, `out_of_scope`. `out_of_scope` is a training label only: it marks concerns whose specialty this clinic does not have (dental, eye, pregnancy and women's health, mental health, memory, neurology, urology and administrative requests) and resolves to `general_medicine` at decision time. The original hand-written cases have no `label`; it is derived by `primary_label`.
- `acceptable`: specialties a clinician would accept as a first stop. The routing metrics use this list.
- `family`: scenario id. A family never appears in more than one split.
- `tags`: the first tag is the writing style (`plain`, `terse`, `rambling`, `typos`, `indirect`, `multi_system`, `parent`, `nonclinical`, `hard_negative`, and in round 2 `dictated`, `abbrev`, `third_person`); `pediatric` is added for ages under 18 and `unsupported` for `out_of_scope`.

## Provenance and caveats

- Written by Claude in October 2026 sessions of this project (generated cases only, rounds 1 and 2); the 90 cases in `routing_cases.yaml` were written by the developer.
- Labels are NOT clinician-reviewed. They must be reviewed before any number computed on them is treated as ground truth.
- The generated cases share one author's style, so scores on them may be optimistic compared with real patient phrasing. Report the hand-written 90 as a separate slice.
- Near-duplicates (cosine similarity of 0.95 or more with the embedding model) of test and held-out cases were removed from train and val, and held-out cases that were near-duplicates of any existing case were dropped (39 of 257).
- Emergency presentations (for example chest pain or stroke symptoms) are deliberately absent: the rule-based red-flag engine handles them before routing.
