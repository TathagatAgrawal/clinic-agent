# Replacing hand-tuned routing thresholds with a trained, calibrated classifier: an experimental report

> **Archived: round 1 of this experiment (812 training/validation cases).** It is kept unchanged for the record, apart from this note. Round 2 doubled the data, added a fresh held-out test set, studied hyperparameters, and is the current report: [../trained-specialty-router.md](../trained-specialty-router.md). Note that the datasets in `eval/` have since grown, so re-running the round 1 scripts no longer reproduces round 1 exactly; the round 1 artifact is `models/routing_classifier.v1.*` and its raw results are in the JSON files next to this report.


Clinic Agent project, GitHub issue #39. Experiments run on 18 October 2026. Branch `feat/trained-specialty-router`.

## Abstract

Our clinic scheduling assistant has to decide, from a few free-text words written by a patient, which department should see them. Until now that decision was made by comparing the text with example phrases for each department and applying thresholds that a developer tuned by hand. We asked whether a small machine-learned classifier, trained on a larger labeled dataset and checked for calibration, could do the job better or more safely. We wrote a synthetic dataset of 1,012 labeled patient concerns, split into training (603), validation (209) and test (200) cases, and trained a six-class logistic regression on top of the sentence embedding the system already computes. On the 200 held-out test cases the classifier made half as many wrong-specialist choices as the hand-tuned router (1 versus 2, or 0.5% versus 1.0%) and never sent a concern the clinic cannot serve to a specialist, but it sent 3 percentage points more patients to General Medicine and picked an acceptable department 2 points less often. None of these differences is statistically significant on a test set of this size. The classifier was much better behaved on messy text (typos, chatty phrasing) than a first version, after we trained it on perturbed copies of its own training cases. Because the evidence is small, the data is synthetic, and the labels have not been reviewed by a clinician, we implemented the classifier as an opt-in routing policy (v3) and kept the hand-tuned thresholds (v2) as the default.

## 1. Introduction

A patient who writes "my left hand keeps going numb and tingly" needs to be offered appointment times with a suitable doctor. The first step is choosing a department. The clinic has four specialties (Pediatrics, Dermatology, ENT, Orthopedics) and General Medicine, which is the normal first stop and can refer on. Two properties of this decision shape everything that follows:

- **Mistakes are not symmetric.** Sending a patient to General Medicine when a specialist would have been acceptable costs some time. Sending a patient to the wrong specialist is the error we most want to avoid. The system therefore only chooses a specialist when it is confident, and falls back to General Medicine otherwise.
- **The system never diagnoses.** Emergency wording is caught by a separate rule-based safety check before routing. The router only suggests a department.

The existing router (called the *similarity router* below) turns the patient's text into a vector of numbers (an *embedding*), measures how close it is to a handful of example phrases per department, and picks a specialist only if two hand-set thresholds are passed. Those thresholds were adjusted by looking at the results on 90 developer-written cases and nudging them until the error rate dropped. That has three weaknesses. The reported accuracy is optimistic, because the same cases were used for tuning and for reporting. A similarity score of 0.66 does not mean "66% sure", so the confidence cannot be checked. And 90 cases are too few to know how the router behaves on phrasing it has not seen.

This report describes an alternative, the *classifier router*: a model trained on a larger dataset that outputs calibrated probabilities, evaluated with cross-validation and a held-out test set. We ask four questions:

1. Does it make fewer wrong-specialist mistakes than the hand-tuned router?
2. What does it cost in patients sent to General Medicine?
3. Are its probabilities trustworthy, so that "73% sure" means about 73%?
4. Is it robust to the way real people write (typos, chatty phrasing)?

## 2. Data

No real patient text was used. All new cases were written by Claude (the AI model used in this project) as synthetic examples, following a plan agreed in advance. Each case holds the patient's words, an age, a *class label*, the list of departments a clinician would accept as a first stop, a writing-style tag, and a *scenario family* identifier.

**Classes.** There are six training classes: General Medicine, Pediatrics, Dermatology, ENT, Orthopedics, and an extra class called *out of scope*. Out-of-scope concerns belong to a specialty this clinic does not have (dental, eye, pregnancy and women's health, mental health, memory problems, neurology, urology, cosmetic or administrative requests). They exist so the model can learn to recognize "not ours" and, at decision time, they are treated like any other low-confidence case: the patient goes to General Medicine.

**Splits.** The dataset was split into three parts (Figure 1).

| Split | Cases | Source | Role |
|---|---|---|---|
| Training | 603 | Written for this project | Fit the model |
| Validation | 209 | Written for this project | Check the model trained without it |
| Test | 200 | 90 written by the developer earlier, plus 110 written for this project | Final comparison |

![Dataset composition](figures/fig1_dataset.png)

**Writing styles.** To avoid a model that only understands neat sentences, cases cover plain wording, terse notes ("tooth pain"), long rambling descriptions, typos, indirect descriptions ("the room spins when I turn over"), mixed body systems, a parent describing a child, non-clinical requests ("I need a sick note"), and *hard negatives* that look like one specialty but belong elsewhere ("burning when I pee" is General Medicine, not a specialist concern).

**Preventing leakage.** Every case belongs to a scenario family (for example, "ear pain after swimming"), and a family never appears in more than one split. After a first draft we measured the similarity of every pair of cases with the same embedding model the system uses, and found that 34 training or validation cases were near-copies (cosine similarity of 0.95 or higher) of test cases; the author had read the existing test cases earlier and echoed their phrasing. Those cases were deleted and replaced with freshly worded ones. A validation script now checks labels, ages, unique identifiers, family isolation, and near-duplicates.

**Important limits of the data.** The new cases share one author's style, so scores on them may be more flattering than scores on real patients. The labels have not been reviewed by a clinician. Emergency presentations were deliberately left out, since the rule-based safety check handles them before routing.

## 3. Methods

### 3.1 The model architecture

The classifier is deliberately small. It is a *multinomial logistic regression*, which is the simplest neural network there is: a single layer with no hidden units. Figure 2 summarizes the data flow.

1. **Text to numbers.** The patient's words are turned into a 384-number vector by a small pre-trained language model, BAAI/bge-small-en-v1.5, run locally through the fastembed library. This is the same embedding the similarity router already used, so adding the classifier needs no new model download and no new service. The vector has unit length.
2. **Age.** The patient's age is placed in one of five bands (under 2, 2 to 11, 12 to 17, 18 to 64, 65 and over) and encoded as five extra numbers, one of which is set to 1.5 and the rest to 0. The model can therefore learn that, for example, a rash in a three-year-old is more likely to be a Pediatrics case. The value 1.5 was chosen by cross-validation (Section 3.4). Age *eligibility* remains a hard rule outside the model: an adult can never be routed to Pediatrics, however probable the model finds it.
3. **One linear layer.** The 389 input numbers (384 + 5) are multiplied by a 6 x 389 weight matrix and a bias is added, giving one score per class. In total the model has 2,340 adjustable numbers.
4. **Softmax.** The six scores are converted to probabilities that add up to one. The probability of the winning class is the model's *confidence*.
5. **Calibration.** We tested three ways of correcting over- or under-confidence (none, temperature scaling, isotonic regression). The simplest was chosen (Section 4.3).
6. **Decision rule.** A specialist is chosen only if (a) it is eligible for the patient's age, (b) it is the single most probable of all six classes, and (c) its probability is at least a threshold `p_min`. Otherwise the patient goes to General Medicine, and the reason is recorded ("out of scope", "General Medicine preferred", or "low confidence"). If the next-best specialist is within 0.05 of the winner, it is offered as a second option.

The model is trained offline. Its weights are saved as a plain numeric file and a small JSON description, so the server only needs numpy (no machine-learning library) and loading a model file cannot run code. If the file is missing or does not match the configured embedding model or specialties, the system logs a warning and uses the similarity router instead.

### 3.2 Why this model

- **Little data.** We have 812 distinct labeled cases for fitting. A model with a few thousand parameters, strongly regularized, fits that without memorizing it. A deeper network would need much more data.
- **Probabilities we can check.** Logistic regression is trained by minimizing log loss, which directly rewards honest probabilities. Our measurements confirm that its raw output is already well calibrated (Section 4.3), so we need no extra correction machinery at runtime.
- **Reuse.** It sits on top of the embedding the system already computes, and runs in microseconds on a CPU.
- **Inspectable and safe to ship.** Weights are a small table of numbers; there is no hidden state and no pickled code.
- **It held up against alternatives.** We compared it with a small neural network with a hidden layer, with extra features describing similarity to the example phrases, and with character-level word-shape features (Section 4.6). None reduced the cross-validated fallback rate meaningfully, so the extra complexity was not justified.

### 3.3 Loss function and optimization

**What the model is trying to do.** Training adjusts the 2,340 numbers so that the model gives a high probability to the correct class of each training case. The score for one case is the *cross-entropy* (also called log loss): the negative natural logarithm of the probability the model gave to the true class. If the model gave the right class probability 0.9, the loss is 0.11; at 0.5 it is 0.69; at 0.1 it is 2.30; as the probability approaches zero the loss grows without limit. The loss is averaged over all training cases, so confident wrong answers are punished much harder than hesitant ones. This is exactly why the trained probabilities tend to be honest: a model that claims 95% certainty and is right only 70% of the time is penalized heavily.

Written as a formula, with `x_i` the 389 input numbers of case `i`, `y_i` its true class, `W` the weight matrix and `b` the biases:

`Loss(W, b) = -(1/N) * sum over cases i of ln( softmax(W x_i + b)[y_i] )  +  (1 / (2 C N)) * sum of all squared weights in W`

The first term is the cross-entropy. The second is an *L2 penalty* that discourages large weights: it keeps the model from memorizing quirks of 600-odd cases. The constant `C` sets the balance: a small `C` means a strong penalty (a simple model that may underfit), a large `C` a weak one (a flexible model that may overfit). We chose `C = 4` by cross-validation (Figure 9). The biases are not penalized. All cases count equally (no class weighting), and training copies with typos or chat-like wrapping count as separate cases (Section 3.4).

**Optimizer.** The loss is convex, so there is one best set of weights and no risk of getting stuck in a poor local solution. We minimize it with L-BFGS (a standard quasi-Newton method) using the whole training set at every step, starting from all-zero weights, so the starting prediction is a uniform guess among the six classes (a loss of ln 6 = 1.79). The optimizer stops when the gradient is essentially zero (scikit-learn's default tolerance of 0.0001), or after 3,000 iterations at most. The released model converged after about 109 iterations. There is no random initialization, no learning rate and no batch ordering to tune, so training is deterministic; the only randomness in the whole procedure is how cases are shuffled into cross-validation folds (seed 0).

The same cross-entropy is used elsewhere: it is the score that picks `C` and the age weight, the score the temperature-scaling calibrator minimizes, and one of the two numbers (with ECE) by which calibration methods were compared.

### 3.4 Training and model selection

Training used the 812 training and validation cases together, so that every choice was based on as much data as possible, with two safeguards against over-optimism.

- **Grouped cross-validation.** Cases were divided into five folds so that all cases of a scenario family sit in the same fold. Each case is then scored by a model that never saw any of its family. We used these *out-of-fold* predictions to choose the regularization strength (C = 4), the age weight (1.5), the calibration method, and the threshold `p_min`. The training and validation splits were also used as a sanity check: a model trained on training alone was scored on validation.
- **Augmentation.** For every training case we also trained on two perturbed copies with the same label: one with a few letters swapped inside longer words, and one wrapped in chat-like text ("hi, ... - can you help?", lower-cased). A first version without this augmentation was fragile to chatty text (Section 4.5).

**Choosing `p_min`.** For each candidate threshold we measured the wrong-specialist rate on the out-of-fold predictions, and chose the smallest threshold for which it was at most 1%. That gave `p_min = 0.73`. In plain terms: the threshold is the least confident the model may be while still keeping mistakes among cross-validated cases at about one in a hundred.

The test split was never used for any of these choices, with one disclosed exception (Section 5).

### 3.5 Metrics

- **Acceptable choice.** The router's choice is in the list of departments a clinician would accept for that case.
- **Wrong-specialist rate.** A specialist was chosen and it is not acceptable. This is the main safety metric.
- **Fallback rate.** The share of patients sent to General Medicine. Falling back is safe but means less help from the router.
- **Out-of-scope leakage.** The share of out-of-scope concerns sent to a specialist.
- **Calibration.** Expected calibration error (ECE): group predictions by stated confidence and measure the average gap between confidence and the share that were right. Zero is perfect.
- **Coverage versus error.** How many patients are sent to a specialist, and how many of those are wrong, as the threshold varies.
- **Uncertainty.** A paired bootstrap (10,000 resamples of the 200 test cases) gives 95% intervals for the difference between routers.

## 4. Results

### 4.1 Cross-validation and validation

On the 812 out-of-fold predictions, the classifier picked the right class (one of six) 83% of the time. With the chosen threshold it sent 53% of patients to General Medicine and had a wrong-specialist rate of 0.99%. The cross-validation set is harder than the test set (it contains more hard negatives and out-of-scope cases), so the fallback rate here is higher than on test.

Precision (when it picks a specialist, how often is that right) was high everywhere (Pediatrics 100%, ENT 99%, Dermatology 98%, Orthopedics 95%). Recall was lower for ENT (65%), Dermatology (72%) and Orthopedics (76%): these are the patients sent to General Medicine instead, which is the price of the safety threshold.

Trained on the training split only, the model scored on the validation split: 90.9% acceptable choices, 51.2% fallback, 0.5% wrong specialist (1 of 209), out-of-scope leakage 2.9%.

### 4.2 Training curves, learning curve and regularization

Three views of how training behaved. The first two fit the model on the training split alone (with the same augmentation and settings as the released model) and score it on the validation split, so the validation line is genuinely held out.

**Optimization curve (Figure 7).** Training loss falls from 1.61 after the first step to about 0.25 after 30 iterations and flattens by about 50; the optimizer stops at about 109. The final cross-entropy is 0.20 on the training cases and 0.37 on validation cases; the L2 penalty adds about 0.15 to the training objective (dotted line, 0.35 in total). Accuracy over the six classes reaches 98% on training cases and 87% on validation cases. Validation accuracy peaks at 88% around iteration 30 and settles at 87%, a small drop, but the validation *loss* never turns upward. That is the classic sign of overfitting not yet being a problem: the penalty keeps the weights modest, so no early stopping was needed and we train to convergence.

![Training curves](figures/fig7_training_curves.png)

**Learning curve (Figure 8).** Here the training set grows (by whole scenario families) from 55 to 603 original cases. Training loss stays at about 0.20 throughout, while validation loss falls steadily from 1.10 to 0.37 and is *still falling* at the right edge (0.39 at 538 cases, 0.37 at 603). The gap between the two lines (about 0.16) is the part of the error that more data should remove. In plain words, the model is limited by how much data we have, not by its capacity, which agrees with the finding that a bigger model did not help (Section 4.6). The most useful next step for accuracy is more, independently written, clinician-reviewed cases.

![Learning curve](figures/fig8_learning_curve.png)

**Regularization curve (Figure 9).** Cross-validated log loss against `C` has the expected U shape. Too much regularization (`C = 0.5`) underfits (0.62) and too little (`C = 64`) overfits (0.63); the minimum, 0.48, is at `C = 4` to 8. The curves for different age weights show that age helps: with no age information the best loss is 0.55, with the chosen age weight it is 0.48. Weights from 0.8 to 3.0 are almost indistinguishable, so the exact value of 1.5 matters little.

![Regularization curve](figures/fig9_regularization.png)

### 4.3 Calibration

Without any correction the model's confidence differed from its accuracy by 3.0 percentage points on average (ECE 0.030). Temperature scaling improved this to 0.027 and isotonic regression to 0.026, but isotonic regression increased log loss from 0.482 to 0.540 (it overfits on this much data). Our first run picked isotonic regression because its ECE was lower by 0.0007, which is noise, so we adopted a rule (added after that run): use a more complex correction only if it lowers ECE by at least 0.005. None does, so the raw output is used. Figure 2 shows the reliability diagram: dots near the dashed diagonal mean "the model's stated confidence matches how often it is right". On the test split ECE was 0.053, a larger gap, but with 200 cases and several bins holding fewer than ten cases that value is noisy; the dots are on both sides of the diagonal rather than consistently over-confident.

![Reliability diagrams](figures/fig2_reliability.png)

### 4.4 Test split: classifier versus hand-tuned thresholds

Both routers decided the same 200 test cases (Figure 4, left group; Table 1).

| Metric on 200 test cases | Similarity router (v2) | Classifier (v3) | Difference (95% interval) |
|---|---|---|---|
| Acceptable choice | 95.5% (191) | 93.5% (187) | -2.0 pts (-6.0 to +2.0) |
| Sent to General Medicine | 40.0% (80) | 43.0% (86) | +3.0 pts (-2.0 to +8.0) |
| Wrong specialist | 1.0% (2) | 0.5% (1) | -0.5 pts (-1.5 to 0.0) |
| Out-of-scope cases sent to a specialist | 1 of 26 | 0 of 26 | |
| Specialist cases sent to General Medicine | 12 of 130 | 17 of 130 | |

Table 1. Test results. Counts are in parentheses.

Reading the table in plain words: the classifier made one wrong-specialist error where the hand-tuned router made two, and it was a little more cautious, sending five more specialist cases to General Medicine. The error that only the hand-tuned router made was the out-of-scope concern "my left hand keeps going numb and tingly", which it sent to a specialist. The one error both made was "my skin and the whites of my eyes have turned yellow" (a General Medicine concern that both routers sent to a specialist). With so few errors, the difference between 1 and 2 is well within chance, and all three intervals include zero or touch it.

The hand-written 90 cases give a similar picture (97.8% versus 96.7% acceptable, both 1.1% wrong); on the 110 newly written cases the classifier had no wrong-specialist errors and the hand-tuned router had one. One caution favors the hand-tuned router: its example phrases were written by the same developer who wrote the 90 hand-written test cases, and several are nearly identical to them ("fungal infection between my toes"), so its score on that subset is flattered.

![Comparison](figures/fig4_comparison.png)

### 4.5 Robustness to messy text

We made two perturbed copies of the test cases (letters swapped in some words; text wrapped in "hi, ... - can you help?" and lower-cased) and measured both routers again (Figure 4, middle and right groups).

| Condition | Router | Acceptable | Fallback | Wrong specialist | Out-of-scope leakage |
|---|---|---|---|---|---|
| Typos | Similarity | 92.0% | 44.5% | 1.0% | 7.7% |
| Typos | Classifier | 93.0% | 44.5% | 0.0% | 0.0% |
| Chatty | Similarity | 93.5% | 44.5% | 0.5% | 3.8% |
| Chatty | Classifier | 92.5% | 44.0% | 0.5% | 0.0% |

The first version of the classifier, trained without the perturbed copies, dropped to 85.5% acceptable and sent 53.0% of patients to General Medicine on the chatty text (Figure 5's baseline shows the same weakness in cross-validation). Training on perturbed copies removed the gap. Both routers lose a few points on messy text, so neither is immune.

### 4.6 Alternatives we tried

All variants below were compared by grouped cross-validation on the 812 cases, measuring the fallback rate at the smallest threshold that keeps wrong-specialist at or under 1% (Figure 5; the vertical axis starts at 45%).

![Model variants](figures/fig5_ablation.png)

Differences between variants were small (51 to 54% on clean text). Adding the perturbed copies mainly helped on chatty text (54.1% to 52.5%), adding similarity-to-example-phrase features or character n-gram features changed little, and a small neural network with one hidden layer was slightly worse. We therefore kept the simplest model plus augmentation. The limit appears to be the embedding and the genuinely ambiguous cases in the data, not the classifier family.

### 4.7 Coverage versus error, and where the errors are

Figure 3 shows how the wrong-specialist rate rises as more patients are sent to a specialist. In cross-validation the curve is flat and low up to about 45% coverage and then climbs steeply: sending the last 10% of patients to specialists costs several percentage points of errors. On the test split the classifier's curve passes close to the hand-tuned router's single operating point, so the two are effectively on the same trade-off curve. The classifier's advantage is that this curve exists and can be read, so the threshold can be moved deliberately.

![Coverage versus error](figures/fig3_coverage.png)

Figure 6 shows where test cases were routed. The classifier never sent a Pediatrics case to the wrong place, and its weakest class was ENT (68% recall), where the hand-tuned router did better (87%).

![Confusion matrix](figures/fig6_confusion.png)

## 5. Discussion and limitations

- **The headline is "comparable, with a safety lean", not "better".** The classifier trades slightly more General Medicine referrals for slightly fewer wrong-specialist ones, and the data cannot separate that from chance.
- **Synthetic, unreviewed labels.** All numbers depend on labels written by an AI model and a developer. A clinician may disagree with some of them, especially borderline cases (is a general neck lump an ENT or a General Medicine concern?).
- **Test split exposure.** We looked at test results twice. The first run showed the robustness weakness, which led us to add augmentation (chosen using cross-validation experiments, not the test split), and the final model was then evaluated again. The test set is therefore not completely untouched, and the final numbers should be read with that in mind.
- **Single author, small test.** One test error is a difference of half a percentage point. Larger, independently written, clinician-reviewed data is needed to decide between two routers this close.
- **Age features come from one assumption.** Age bands and the eligibility rule are taken from the clinic's configuration, not learned. Gender was not used: the app does not collect it, and it is not expected to help routing.
- **Fairness.** We checked children versus adults only. The classifier's children's results were similar to the adults' (94.9% versus 93.2% acceptable); we did not have data to test other groups such as non-native writers beyond the typo simulation.

## 6. Conclusion and decision

A small logistic-regression classifier on top of the system's existing embedding gives calibrated probabilities, handles messy text after augmentation, and, on a 200-case held-out set, matched the hand-tuned router closely: no worse on wrong-specialist errors (one versus two), slightly more cautious (43% versus 40% sent to General Medicine), and never leaking out-of-scope concerns to a specialist. It does not provide an accuracy gain. Its main value is that its confidence is measurable and its threshold is chosen from data.

**Decision: the hand-tuned thresholds are still the default; the classifier was not adopted as the live router.** The classifier meets the pre-agreed ship gate (its wrong-specialist rate on test is not worse than the hand-tuned router's), but the margin is one case, the data is synthetic and unreviewed by a clinician, the test set was seen twice, and the classifier costs a few more General Medicine referrals. We therefore ship it as an opt-in routing policy (`config/routing_policy.v3.yaml`, selected with `ROUTING_POLICY_FILE=routing_policy.v3.yaml`); the application default remains `routing_policy.v2.yaml`. If the artifact is missing or incompatible the system falls back to the similarity router automatically.

**Before adopting the classifier as the default** we recommend: (1) a clinician reviews the labels, starting with the test set and the cases where the routers disagree; (2) the test set is extended with independently written cases (ideally from real, de-identified intake wording, with consent and privacy review); (3) the comparison is repeated and the classifier is adopted only if it again matches or beats the current router on wrong-specialist errors; (4) as a follow-up, fine-tune the embedding model on this dataset, since the ablation suggests the embedding, not the classifier, is the limiting factor.

## Appendix: reproducing the results

```bash
uv run clinic-agent train-router                      # trains, writes models/routing_classifier.v1.{npz,json}
uv run clinic-agent eval-routing --router both        # compares both routers on the test split
uv run --with matplotlib python docs/reports/make_router_figures.py   # regenerates the figures
uv run pytest tests/test_router_classifier.py
```

| Item | Value |
|---|---|
| Embedding model | BAAI/bge-small-en-v1.5 (384 dimensions), via fastembed |
| Model | Multinomial logistic regression, 389 inputs, 6 outputs, 2,340 parameters |
| Loss | Cross-entropy (log loss) plus an L2 penalty on the weights, C = 4 (chosen by cross-validation from 0.5 to 64) |
| Optimizer | L-BFGS, full batch, zero initialization, tolerance 0.0001; converged after about 109 iterations (limit 3,000) |
| Age weight | 1.5 (chosen from 0, 0.2, 0.4, 0.8, 1.5, 3.0) |
| Augmentation | Original + typo copy + chatty copy of each training case |
| Calibration | None (raw softmax); temperature and isotonic compared |
| Threshold `p_min` | 0.73 (smallest with at most 1% wrong specialist in cross-validation) |
| Second-option margin | 0.05 |
| Cross-validation | 5 folds, grouped by scenario family and stratified by class, seed 0 |
| Data | `eval/routing_train.yaml`, `eval/routing_val.yaml`, `eval/routing_cases.yaml` + `eval/routing_test.yaml`; see `eval/ROUTER_DATASET.md` |
| Raw outputs | `models/routing_classifier.v1.json`, `eval/reports/routing-compare-routing.v3-both-*.json`, `docs/reports/router_bootstrap.json`, `docs/reports/router_training_curves.json` |
