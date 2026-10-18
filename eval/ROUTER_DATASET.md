# Router dataset

Cases for training, tuning and testing the trained specialty router (issue #39). Every case is synthetic: no real patient text was used.

| Split | File | Cases | Purpose |
|-------|------|-------|---------|
| train | `routing_train.yaml` | 603 | fit the classifier |
| val | `routing_val.yaml` | 209 | choose hyperparameters, the calibration method and `p_min` |
| test | `routing_cases.yaml` (90 hand-written by the developer) plus `routing_test.yaml` (110 generated) | 200 | frozen; evaluated once at the end |

Load a split with `clinic_agent.evaluation.cases.load_split`. Validate the dataset (labels, ids, family isolation, near-duplicates) with `clinic_agent.training.dataset.validate`.

## Fields

- `label`: the training class, one of `general_medicine`, `pediatrics`, `dermatology`, `ent`, `orthopedics`, `out_of_scope`. `out_of_scope` is a training label only: it marks concerns whose specialty this clinic does not have (dental, eye, pregnancy and women's health, mental health, memory, neurology, urology and administrative requests) and resolves to `general_medicine` at decision time. The original hand-written cases have no `label`; it is derived by `primary_label`.
- `acceptable`: specialties a clinician would accept as a first stop. The routing metrics use this list.
- `family`: scenario id. A family never appears in more than one split.
- `tags`: the first tag is the writing style (`plain`, `terse`, `rambling`, `typos`, `indirect`, `multi_system`, `parent`, `nonclinical`, `hard_negative`); `pediatric` is added for ages under 18 and `unsupported` for `out_of_scope`.

## Provenance and caveats

- Written by Claude in October 2026 sessions of this project (generated cases only); the 90 cases in `routing_cases.yaml` were written by the developer.
- Labels are NOT clinician-reviewed. They must be reviewed before any number computed on them is treated as ground truth.
- The generated cases share one author's style, so scores on them may be optimistic compared with real patient phrasing. Report the hand-written 90 as a separate slice.
- Near-duplicates (cosine similarity of 0.95 or more with the embedding model) of test cases were removed from train and val.
- Emergency presentations (for example chest pain or stroke symptoms) are deliberately absent: the rule-based red-flag engine handles them before routing.
