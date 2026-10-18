# A trained, calibrated classifier for routing patients to departments: round 2 (more data, tuning study, fresh held-out test, bge-base embedding)

Clinic Agent project, GitHub issue #39. Experiments run on 18 October 2026. Branch `feat/trained-specialty-router`. This report replaces and extends the round 1 report, which is archived in [round1/trained-specialty-router-round1.md](round1/trained-specialty-router-round1.md).

## Abstract

The clinic scheduling assistant must decide, from a few free-text words written by a patient, which department should see them. The original router compared the text with example phrases and applied hand-tuned thresholds. In round 1 we trained a small classifier on 812 synthetic cases; it matched the hand-tuned router, but the learning curve showed that the model was limited by data. In round 2 we nearly doubled the data to 1,520 training and validation cases, wrote a fresh held-out test set of 218 cases before retraining, studied which hyperparameters matter, and fixed the decision rule for adopting the classifier before looking at the held-out results. With more data, the cross-validated log loss fell from 0.482 to 0.365. On the held-out set the classifier chose an acceptable department for 93.1% of cases against 85.3% for the hand-tuned router, made no wrong-specialist choices against 8 (3.7%), and sent fewer patients to General Medicine (52.8% against 55.5%). Every one of the hand-tuned router's eight errors was a wrong routing to Orthopedics. Tuning the classifier's own settings (regularization strength, age encoding, augmentation, class weights) made almost no difference; changing the embedding model from bge-small to bge-base lowered log loss by a further 20% and was the only change with real headroom. On the held-out set the bge-base classifier chose an acceptable department for 97.2% of cases, sent 47.2% to General Medicine and made no wrong-specialist choice. We then used bge-base for the whole application and tested the hand-tuned similarity router on it too: with its old thresholds it sends 84% of held-out patients to General Medicine, and with thresholds re-tuned on the training data it reaches only 78.0% acceptable choices and a 68.3% fallback rate, far behind the classifier; even thresholds chosen with knowledge of the test set could not match the classifier's trade-off. **The bge-base classifier is now the default router (routing policy v5), with the re-tuned bge-base similarity router as an automatic fallback.** Important limits remain: the data is synthetic, written by one author, and has not been reviewed by a clinician, and the choice of bge-base was made after, not before, the first held-out look.

## 1. Introduction

A patient who writes "my left hand keeps going numb and tingly" needs to be offered appointment times with a suitable doctor. The first step is choosing a department. The clinic has four specialties (Pediatrics, Dermatology, ENT, Orthopedics) and General Medicine, the normal first stop that can refer on. Two properties of this decision shape everything below:

- **Mistakes are not symmetric.** Sending a patient to General Medicine when a specialist would also have been acceptable costs some time. Sending a patient to the wrong specialist is the error we most want to avoid. The router therefore chooses a specialist only when confident and otherwise falls back to General Medicine.
- **The system never diagnoses.** Emergency wording is caught by a separate rule-based safety check before routing. The router only suggests a department.

The *similarity router* (the original) turns the patient's text into a vector of numbers (an *embedding*), measures its closeness to a handful of example phrases per department, and picks a specialist only if two hand-set thresholds are passed. The *classifier router* is a small model trained on labeled examples that outputs a probability for each department, with the probabilities checked for honesty (*calibration*).

Round 1 (see the archived report) trained the classifier on 812 cases and found it comparable to the similarity router, with a learning curve that was still falling. This round asks:

1. Does doubling the data improve the model as the learning curve predicted?
2. Which of the model's settings (hyperparameters) matter, and would more tuning help?
3. On a test set that no model-building decision has ever seen, is the classifier better than, equal to, or worse than the similarity router?
4. Should the classifier become the router the application actually uses?

## 2. Data

No real patient text was used. All new cases were written by Claude (the AI model used in this project) as synthetic examples. Each case holds the patient's words, an age, a *class label*, the list of departments a clinician would accept as a first stop, a writing-style tag, and a *scenario family* identifier (for example "ear pain after swimming"). A family never appears in more than one split.

**Classes.** Six classes: General Medicine, Pediatrics, Dermatology, ENT, Orthopedics, and *out of scope* (a concern for a specialty the clinic does not have: dental, eye, pregnancy and women's health, mental health, memory problems, neurology, urology, cosmetic or administrative requests). At decision time, out of scope is handled like any low-confidence case: the patient goes to General Medicine.

**Splits (Figure 1).**

| Split | Cases | Role |
|---|---|---|
| Training | 1,196 (round 1: 603) | Fit the model |
| Validation | 324 (round 1: 209) | Training data for the final model; also used to check a model trained without it |
| Development test | 200 | The round 1 test set (90 written by the developer, 110 by Claude). It was looked at in round 1 (twice) and is looked at again here, so it is no longer a clean test |
| **Held-out test** | **218** | **New. Written before any round 2 training, never used for training or tuning, evaluated once for the decision** |

![Dataset composition](figures/fig1_dataset.png)

Training and validation together contain 1,520 cases from 925 distinct scenario families (round 1: 812 cases). Round 2 added emphasis on the weaker classes (ENT, Dermatology), more writing styles that resemble real typing (dictated text without punctuation, clinical abbreviations such as "c/o fever x3 days", third-person descriptions such as "my husband has..."), and more hard negatives.

**Held-out protocol.** The held-out cases were written first, in a style leaning toward real typing. Then every new case was compared (with the same embedding model the system uses) against every case already in the dataset. Any new case with cosine similarity of 0.95 or more to an existing one was dropped: 39 held-out candidates (257 written, 218 kept), and 90 new training or validation cases (including 25 too close to a test case). The validation script checks labels, ages, unique identifiers, family isolation and near-duplicates, and the dataset passes it.

**Important limits of the data.** All new cases come from one author, and that author also wrote the training data, so the held-out set is *independent in content but not in style*. Scores on it are probably more flattering to the classifier than scores on real patients, and the similarity router, whose example phrases and thresholds were written by someone else, is at a disadvantage. The 90 developer-written cases in the development test set are the only independently authored slice; we report them separately. Labels have not been reviewed by a clinician. Emergency presentations were deliberately left out.

## 3. Methods

### 3.1 The model architecture

The description below is of the bge-small classifier, which was the primary candidate of this round. The bge-base classifier that was later adopted (Section 4.10) is identical except that the embedding has 768 numbers, so it has 773 inputs and 4,644 adjustable numbers, and its cross-validation chose an age weight of 1.5 and `p_min = 0.76`.

The classifier is deliberately small: a *multinomial logistic regression*, the simplest neural network there is (a single layer with no hidden units).

1. **Text to numbers.** The patient's words become a 384-number vector from a small pre-trained language model, BAAI/bge-small-en-v1.5, run locally through the fastembed library. This is the embedding the application already computed for the similarity router, so the classifier needs no new model or service (about 2.7 milliseconds per query).
2. **Age.** The age is placed in one of five bands (under 2, 2 to 11, 12 to 17, 18 to 64, 65 and over) and encoded as five extra numbers, one of which is set to 0.8 and the rest to 0. Age *eligibility* remains a hard rule outside the model: an adult can never be routed to Pediatrics, however probable the model finds it.
3. **One linear layer.** The 389 inputs (384 + 5) are multiplied by a 6 x 389 weight matrix and a bias is added, giving one score per class: 2,340 adjustable numbers in total.
4. **Softmax.** The six scores become probabilities that add up to one. The probability of the winning class is the model's *confidence*.
5. **Decision rule.** A specialist is chosen only if (a) the patient's age makes it eligible, (b) it is the most probable of all six classes, and (c) its probability is at least `p_min` (0.81). Otherwise the patient goes to General Medicine and the reason is recorded. A runner-up within 0.05 probability of the winner is offered as a second option.

The model is trained offline. Its weights are stored as a plain numeric file plus a small JSON description (embedding model, classes, calibration, training-data hashes, metrics), so the server needs only numpy and loading a model file cannot run code. If the file is missing or does not match the configuration, the system logs a warning and uses the similarity router instead.

### 3.2 Why this model

- **Little data.** The model learns from about 1,500 distinct cases. A model with a couple of thousand numbers and a strong penalty on large weights fits that without memorizing it. A deeper network would need far more data; in round 1 a small neural network with a hidden layer was slightly worse.
- **Honest probabilities.** The model is trained by minimizing log loss, which directly rewards honest probabilities. Its raw output turns out to be well calibrated (Section 4.6), so no correction step is needed at runtime.
- **Reuse and speed.** It sits on the embedding the application already computes, and scoring is one matrix multiplication.
- **Inspectable and safe to ship.** The weights are a small table of numbers, with no hidden state and no pickled code.
- **It held up against alternatives.** Round 1 compared it with a hidden-layer network, extra similarity features and character-level text features without a meaningful gain. Section 4.4 adds a hyperparameter study.

### 3.3 Loss function and optimization

Training adjusts the 2,340 numbers so that the model gives high probability to each case's correct class. The score for one case is the *cross-entropy* (log loss): the negative natural logarithm of the probability the model gave to the true class. A probability of 0.9 costs 0.11, 0.5 costs 0.69, 0.1 costs 2.30, and the cost grows without limit as the probability approaches zero. Confident wrong answers are therefore punished much harder than hesitant ones, which is why the trained probabilities tend to be honest.

With `x_i` the 389 input numbers of case `i`, `y_i` its true class, `W` the weights, `b` the biases and `N` the number of training rows:

`Loss(W, b) = -(1/N) * sum over rows i of ln( softmax(W x_i + b)[y_i] )  +  (1 / (2 C N)) * sum of all squared weights in W`

The first term is the cross-entropy. The second is an *L2 penalty* that discourages large weights. The constant `C` balances the two: small `C` means a strong penalty (a simpler model that may underfit), large `C` a weak one (a flexible model that may overfit). Biases are not penalized and all rows count equally.

The loss is convex, so there is a single best answer and no risk of getting stuck in a poor local solution. We minimize it with L-BFGS (a standard quasi-Newton method) on the whole training set at every step, starting from all-zero weights (a uniform guess among six classes, loss ln 6 = 1.79), stopping when the gradient is essentially zero (tolerance 0.0001, at most 3,000 iterations). There is no random initialization, learning rate or batch order, so training is deterministic; the only randomness in the procedure is how families are shuffled into cross-validation folds (seed 0).

### 3.4 Training data actually used, and effective size

Training uses *augmentation*: besides each original case, the model is trained on two perturbed copies with the same label, one with a few letters swapped inside longer words (typos), and one wrapped in chat-like text ("hi, ... - can you help?", lower-cased). Augmentation is kept in round 2. The consequence for size is:

| Fit | Original cases | Rows fitted (original + 2 copies) |
|---|---|---|
| Released model | 1,520 (train + val) | **4,560** |
| Train-only model for the training and learning curves | 1,196 | 3,588 |
| Each cross-validation fold | about 1,200 | about 3,650 (held-out cases are always originals) |

The 4,560 rows are not 4,560 independent pieces of information: the copies are the same sentences with swapped letters or a chat wrapper. The honest effective size is 1,520 distinct cases (925 scenario families) plus a robustness bonus. Calibration, `p_min` and all model choices were made only from out-of-fold predictions on the 1,520 original cases; the held-out evaluation used original cases (plus separate perturbed copies for the robustness check).

### 3.5 Hyperparameters

| Hyperparameter | Value | How it was set |
|---|---|---|
| Regularization strength `C` | 8 | Grid search by cross-validated log loss (Section 4.4); the optimum is flat |
| Age weight | 0.8 | Same grid |
| Age band edges | 2, 12, 18, 65 years | Judgement (matches the clinic's pediatric cut-off); alternatives compared |
| Augmentation | typos + chatty wrapper, one copy of each | Judgement; alternatives compared |
| Class weights | none | Alternative (balanced) compared |
| Embedding model | bge-small-en-v1.5, 384 numbers | Fixed by the application; alternatives compared |
| Calibration | none (raw softmax) | Rule: a more flexible corrector must lower expected calibration error by at least 0.005 |
| Threshold `p_min` | 0.81 | Smallest value with at most 1% wrong specialists in cross-validation |
| Second-option margin | 0.05 | Judgement |
| Optimizer | L-BFGS, tolerance 0.0001, 3,000 iterations at most | Not tuned; affects only convergence |
| Cross-validation | 5 folds, grouped by family, stratified by class, seed 0 | Fixed |

### 3.6 Selection, and the adoption rule fixed in advance

As in round 1, all choices came from family-grouped five-fold cross-validation over the 1,520 training and validation cases, so each case is scored by a model that never saw any case from its family. The training split alone, scored on validation, serves as a sanity check.

Before looking at any held-out result, we fixed this rule: **the classifier replaces the similarity router as the default only if, on the held-out set, (1) its wrong-specialist rate is no worse, (2) its acceptable-choice rate is not lower by more than 1 percentage point, and (3) its fallback rate (share sent to General Medicine) is not higher by more than 3 percentage points.** The primary candidate was the classifier on the deployed embedding (bge-small). A second candidate with the larger bge-base embedding was declared *exploratory* and not eligible for the decision. Adopting bge-base afterwards (Section 4.10) was therefore a later, post-hoc decision, supported by the cross-validation evidence that preceded the held-out run and by the held-out numbers themselves.

### 3.7 Metrics

- **Acceptable choice:** the router's choice is among the departments a clinician would accept.
- **Wrong-specialist rate:** a specialist was chosen and it is not acceptable. The main safety metric.
- **Fallback rate:** the share of patients sent to General Medicine. Safe, but means less help from the router.
- **Out-of-scope leakage:** out-of-scope concerns sent to a specialist.
- **Expected calibration error (ECE):** the average gap between stated confidence and the share of predictions that were right, in confidence bins. Zero is perfect.
- **Uncertainty:** a paired bootstrap (10,000 resamples of the test cases) gives 95% intervals for differences between routers.

## 4. Results

### 4.1 Does more data help?

Yes. Doubling the data (812 to 1,520 cases) lowered the cross-validated log loss from 0.482 to 0.365 and raised the six-class accuracy from 83.2% to 86.6% (Figure 2, first two bars). With the same decision rule at its cross-validated threshold, wrong specialists were held at 0.9% and 52.0% of patients were sent to General Medicine. The model was also more confidently correct: when it picks a specialist, precision is 100% for Pediatrics, 98% for ENT, 98% for Orthopedics and 96% for Dermatology, with recall of 97%, 71%, 76% and 74%; the missing recall is the patients the safety threshold sends to General Medicine instead.

![Effect of more data and a larger embedding model](figures/fig2_scaling.png)

Trained on the training split only and scored on validation (324 cases): 92.9% acceptable choices, 50.0% fallback, one wrong-specialist case (0.3%), no out-of-scope concern sent to a specialist.

### 4.2 Training curves

These curves come from fitting the model on the training split alone (1,196 cases, 3,588 rows) with the released settings, and scoring the validation split (Figure 3).

Training loss falls from 1.67 after the first step to about 0.24 after 30 iterations and flattens by about 70; the optimizer stops after about 111 iterations. The final cross-entropy is 0.14 on training rows and 0.28 on validation cases; the L2 penalty adds about 0.10 to the training objective (dotted line). Accuracy over the six classes reaches 98% on training rows and 89% on validation cases. Validation accuracy peaks at 89.2% around iteration 30 and settles at 88.9%, and the validation *loss* never turns upward, so the penalty is keeping overfitting in check and no early stopping is needed.

![Training curves](figures/fig3_training_curves.png)

### 4.3 Learning curve

Figure 4 grows the training set by whole scenario families, from 65 to 1,196 cases. Training loss stays between 0.10 and 0.14, while validation loss falls from 0.87 to 0.28. The curve is still falling at the right edge, but more slowly: the last three additions of about 120 cases each lowered validation loss by 0.018, 0.010 and 0.010. The gap between the two lines (about 0.14) is the part of the error that more data should remove. In round 1 the same curve was steeper at its right edge, so the data doubling captured much of the available gain, and further data should help less per case.

![Learning curve](figures/fig4_learning_curve.png)

### 4.4 Hyperparameter sensitivity: would tuning help?

We re-scored many alternatives by the same cross-validation (Figure 5). The numbers below are cross-validated log loss (lower is better).

- **`C` and age weight (panel a).** The surface is flat near its minimum: `C` from 6 to 12 and any age weight of 0.8 or more land between 0.365 and 0.373. Poor values are noticeably worse (0.44 at `C = 1`, 0.41 at `C = 32`), so the setting matters only when badly chosen. A finer search would gain less than 0.001.
- **Augmentation (b).** No augmentation 0.384; typos only 0.368; chatty wrapper only 0.369; both (used) 0.365; both with two random copies of each 0.360. Augmentation helps by about 0.02 and more copies help a little more.
- **Age encoding (c).** Without age 0.421, so age information is worth 0.056 of log loss; child/adult only 0.367; five bands (used) 0.365; nine bands 0.365. The exact banding does not matter.
- **Class weights.** Balanced weighting 0.362 against 0.365 (used) with slightly higher fallback (52.6% against 52.0%): no meaningful difference.
- **Embedding model (d).** bge-small (used) 0.365; all-MiniLM-L6-v2 0.376; **bge-base 0.291**, with six-class accuracy of 89.2% and a fallback of 47.8% at the cross-validated threshold, against 86.6% and 52.0%. The larger model takes about 7.6 milliseconds per query against 2.7.

So tuning the classifier's own settings would not help: they are already near their optimum. The only lever with real headroom is the embedding model, which is not a setting of the classifier but a system-wide choice (the same model feeds the doctor ranking and the similarity router's thresholds). We therefore trained a bge-base classifier as an exploratory candidate but did not make it the primary one.

![Hyperparameter sensitivity](figures/fig5_sensitivity.png)

### 4.5 Held-out test: classifier versus hand-tuned thresholds

Both routers decided the same 218 held-out cases (Figure 6, left group; Table 1). Nothing about the classifier was tuned on these cases.

| Held-out, 218 cases | Similarity router (v2) | Classifier, bge-small (primary) | Classifier, bge-base (exploratory at the time, adopted later) |
|---|---|---|---|
| Acceptable choice | 85.3% (186) | **93.1% (203)** | 97.2% (212) |
| Sent to General Medicine | 55.5% (121) | **52.8% (115)** | 47.2% (103) |
| Wrong specialist | 3.7% (8) | **0.0% (0)** | 0.0% (0) |
| Out-of-scope concerns sent to a specialist (41) | 3 | **0** | 0 |
| Specialist cases sent to General Medicine (123) | 31 | **20** | 8 |

Table 1. Held-out results (counts in parentheses). Paired bootstrap, classifier (bge-small) minus similarity router: acceptable choice **+7.8 points (95% interval +2.8 to +12.8)**; fallback **-2.7 points (-8.3 to +2.3)**; wrong specialist **-3.7 points (-6.4 to -1.4)**. For bge-base: +11.9 (+7.3 to +16.5), -8.3 (-13.3 to -3.2), -3.7 (-6.4 to -1.4).

The pre-registered rule is met by a wide margin: the wrong-specialist rate is lower, the acceptable-choice rate is 7.8 points higher (the rule only required it not to be more than 1 point lower), and the fallback rate is lower (the rule allowed up to 3 points higher). The reduction in wrong specialists and the gain in acceptable choices are both statistically clear; the fallback difference for the primary candidate is within chance.

![Held-out comparison](figures/fig6_heldout.png)

**Robustness.** On copies of the held-out cases with typos the similarity router fell to 81.7% acceptable (2.8% wrong) and the classifier to 89.4% (0.5% wrong, one case); with the chat wrapper the similarity router was at 81.7% (1.4% wrong) and the classifier at 93.1% (0.0% wrong). Both routers are hurt by typos; the classifier degrades less.

### 4.6 Where the similarity router goes wrong

All eight wrong-specialist choices of the similarity router on the held-out set were routings *to Orthopedics*: "both my ankles swell up by evening and my socks leave deep marks" and "cramps in my legs wake me at night" (General Medicine concerns), "a painful verruca under my foot" and "blisters on my feet after new shoes that have burst and sting" and "my hands are red, dry and cracked from washing them all day" (Dermatology concerns), and "a really bad toothache on the left side", "a painful bulge appeared in my groin when I lifted something" and "I need physiotherapy after my surgery" (out-of-scope concerns). Orthopedics precision for that router was 68%, against 100% for the classifier. This is the same weakness the v2 policy notes described in round 1 (a specialist chosen on a single body-part word: foot, leg, hand, lifting), and the hand-tuned thresholds can only suppress it by raising the bar for everyone. The classifier learned from labeled examples that these concerns do not belong to Orthopedics.

### 4.7 Calibration

Without any correction the model's confidence differs from its accuracy by 1.4 percentage points on average in cross-validation (ECE 0.014). Temperature scaling gave 0.013 and isotonic regression 0.019, and isotonic regression raised log loss from 0.365 to 0.431. By the pre-set rule (a more flexible correction must lower ECE by at least 0.005) none was adopted. ECE on the held-out set is 0.036 and 0.040 on validation; the reliability diagrams (Figure 7) lie close to the diagonal. Calibration is better than in round 1 (0.030).

![Reliability diagrams](figures/fig7_reliability.png)

### 4.8 Coverage versus error

Figure 8 shows how the wrong-specialist rate rises as more patients are sent to a specialist. In cross-validation the curve is low and flat up to about 48% coverage (the chosen threshold) and then climbs. On the held-out set both classifiers' curves lie *below and to the right* of the similarity router's single operating point: more patients reach a specialist with fewer mistakes.

![Coverage versus error](figures/fig8_coverage.png)

The confusion matrix (Figure 9) shows that on held-out cases the bge-small classifier never sent a patient to a wrong specialist; its mistakes were all falls back to General Medicine. Its weakest classes by recall were ENT (70%) and Dermatology (74%), against 63% and 66% for the similarity router; Pediatrics was perfect, and Orthopedics recall was 89% against 65%.

![Confusion matrix](figures/fig9_confusion.png)

### 4.9 The development test set (looked at before)

On the round 1 test set (200 cases, seen in round 1 and not clean any more) the picture is mixed and is shown for completeness (Figure 10).

| Development test, 200 cases | Similarity router | Classifier, bge-small | Classifier, bge-base |
|---|---|---|---|
| Acceptable choice | 95.5% | 94.0% | 96.5% |
| Sent to General Medicine | 40.0% | 43.5% | 38.5% |
| Wrong specialist | 1.0% (2) | 0.0% (0) | 0.0% (0) |
| Out-of-scope concerns sent to a specialist (26) | 1 | 0 | 0 |

On the 90 cases written by the developer, the only independently authored slice, the figures are: similarity 97.8% acceptable, 38.9% fallback, 1.1% wrong; classifier (bge-small) 96.7%, 43.3%, 0.0%; classifier (bge-base) 98.9%, 36.7%, 0.0%. So on independently written phrasing the bge-small classifier is not better than the hand-tuned router on acceptable choices or fallback (it trails by about a point and by four points), and is better only on wrong specialists (none against one). This is the main caution about the large held-out gain in Section 4.5: part of it reflects that the classifier was trained on text from the same author, and the similarity router's example phrases overlap with the developer's own cases.

![Development test comparison](figures/fig10_devtest.png)

### 4.10 The similarity router with the bge-base embedding

To use bge-base for the whole application, the similarity router (which remains as the fallback if the classifier cannot be used) had to run on bge-base as well. The embedding model also feeds the doctor ranking, which cannot keep a different model. We therefore tested the similarity router with each embedding and two sets of thresholds, without touching the database (the example phrases are embedded in memory; the numbers match the database-backed path).

**The old thresholds do not transfer.** The thresholds `tau_high = 0.66` and `margin = 0.06` were tuned for bge-small. bge-base produces lower similarity scores for the same text (the median best-specialist similarity on the training data is 0.58 against 0.68 for bge-small), so the same thresholds are far too strict: they send 83% of the training cases to General Medicine.

**Re-tuning.** For each embedding we searched a grid of `tau_high` (0.40 to 0.95) and margin (0 to 0.20) on the 1,520 training and validation cases only, choosing the smallest fallback rate with at most 1% wrong specialists, the same criterion that set the classifier's `p_min`. This gave `tau_high = 0.67`, margin 0.11 for bge-small and `tau_high = 0.57`, margin 0.12 for bge-base. The development and held-out sets were not used to choose them.

| | Acceptable | Sent to General Medicine | Wrong specialist | Out-of-scope leakage |
|---|---|---|---|---|
| **Held-out, 218 cases** | | | | |
| Similarity, bge-small, v2 thresholds (the original router) | 85.3% | 55.5% | 3.7% (8) | 7.3% |
| Similarity, bge-small, re-tuned | 77.5% | 69.3% | 0.5% (1) | 0.0% |
| Similarity, bge-base, v2 thresholds | 62.8% | 84.4% | 0.0% (0) | 0.0% |
| Similarity, bge-base, re-tuned (the fallback) | 78.0% | 68.3% | 0.5% (1) | 2.4% |
| Classifier, bge-small | 93.1% | 52.8% | 0.0% (0) | 0.0% |
| **Classifier, bge-base (adopted)** | **97.2%** | **47.2%** | **0.0% (0)** | **0.0%** |
| **Development test, 200 cases** | | | | |
| Similarity, bge-small, v2 thresholds | 95.5% | 40.0% | 1.0% (2) | 3.8% |
| Similarity, bge-small, re-tuned | 86.5% | 51.5% | 0.5% (1) | 3.8% |
| Similarity, bge-base, v2 thresholds | 78.5% | 62.5% | 0.0% (0) | 0.0% |
| Similarity, bge-base, re-tuned (the fallback) | 88.0% | 51.5% | 0.0% (0) | 0.0% |
| Classifier, bge-small | 94.0% | 43.5% | 0.0% (0) | 0.0% |
| **Classifier, bge-base (adopted)** | **96.5%** | **38.5%** | **0.0% (0)** | **0.0%** |
| **Developer-written 90 cases (in the development test)** | | | | |
| Similarity, bge-small, v2 thresholds | 97.8% | 38.9% | 1.1% | 0.0% |
| Similarity, bge-base, v2 thresholds | 86.7% | 56.7% | 0.0% | 0.0% |
| Similarity, bge-base, re-tuned (the fallback) | 92.2% | 48.9% | 0.0% | 0.0% |
| Classifier, bge-base (adopted) | 98.9% | 36.7% | 0.0% | 0.0% |

Table 2. The similarity router with each embedding and threshold set, against the classifiers. Counts of wrong-specialist cases are in parentheses. On the held-out cases the bge-base classifier is 19.3 points higher on acceptable choices and 21.1 points lower on fallback than the re-tuned bge-base similarity router; with 218 cases the sampling error of such rates is about 3 points, so these gaps are not chance.

![Similarity router configurations against the classifiers](figures/fig11_similarity_configs.png)

**Reading the table.**

- Moving the similarity router to bge-base does not help it. With the original thresholds it becomes unusable (84% to General Medicine). With thresholds re-tuned properly it is safe (one wrong specialist in 218) but conservative: 78% acceptable and 68% fallback on held-out cases, worse than the original router on bge-small on every metric except wrong specialists.
- The original bge-small router's good numbers on the development test (95.5% acceptable, 40.0% fallback) come at a price visible on the harder held-out set and on the training data (3.7% and 3.8% wrong specialists, with 53% fallback on the training data): its thresholds had been tuned on cases that are also in the development test.
- The classifier on the same embedding is better than the similarity router on all three comparisons, and the bge-base classifier is the best configuration on every split.

**Could better thresholds close the gap?** Figure 12 gives the similarity router every possible advantage: for each embedding it shows the best coverage and wrong-specialist rate that *any* pair of thresholds in the grid reaches on the held-out cases themselves (thresholds picked with the answers in hand). At zero wrong specialists the best similarity router reaches 32% coverage with bge-small and 26% with bge-base; at no more than 1% wrong it reaches 39% and 46%. The bge-base classifier reaches 53% coverage with no wrong specialist and about 57% at 1%. So the gap is not a matter of tuning: the classifier separates the cases better.

![Best achievable trade-off of the similarity router](figures/fig12_frontier.png)

### 4.11 Effect of the embedding change on the doctor ranking

After the specialty is chosen, the same doctor ranking runs whichever router is used (Section 3 of the matching documentation): doctors of the selected specialties who have real availability are scored by `0.35 x spec + 0.25 x focus + 0.25 x earliness + 0.10 x workload + 0.05 x language`. With the classifier, `spec` is the class probability instead of a cosine score, and `focus` is the cosine between the concern and the doctor's profile, min-max rescaled across the candidate pool. We compared the ranking of the seeded doctors under the original configuration (bge-small, similarity router) and the current one (bge-base, classifier) on all 1,938 dataset cases, with availability, workload and language held neutral so that only the embedding-dependent parts can decide (script `docs/reports/doctor_ranking_study.py`, results in `router_doctor_ranking_study.json`). There are no clinician labels for "which doctor is right", so this is a sensitivity study, not an accuracy measurement.

- **Few decisions reach a real choice.** The seeded clinic has one doctor per specialty except General Medicine (two). Of the 1,938 cases, the current router sends 836 to the two General Medicine doctors, 1,102 to a single specialist (no ranking needed) and none to two specialists. The original router produced 1,006, 897 and 35.
- **Between the two General Medicine doctors the choice rests on `focus`.** For the 464 General Medicine cases, the median gap between the two doctors' cosine similarities is 0.030 with bge-small and 0.034 with bge-base, and 15% (bge-small) or 12.5% (bge-base) of cases have a gap under 0.01. Because the rescaling inside a pool of two turns *any* gap into a score of 1 against 0, a gap of 0.005 moves the total by the same 0.25 as a gap of 0.1. The choice is therefore noisy for near-ties.
- **bge-base changes the preferences.** The top doctor changes for 23% of these cases (77% agreement). With bge-small the first doctor (Dr. Rao, whose profile is the broader adult primary care one) is preferred in 60% of cases and with bge-base in 74%. Against a weak, keyword-based proxy label that we built from the two profiles (214 cases, for example "cough" or "blood pressure" for Dr. Rao and "stomach" or "headache" for Dr. Mehta, not a clinical judgement), top-1 agreement was 81.8% with bge-small and 87.4% with bge-base.
- **Two-specialist pools.** In the 35 cases where the original router offered two specialties, the first-ranked specialty's doctor ended up ranked first only 48.6% of the time: the specialty score differs by about 0.01 to 0.03 (times 0.35), while the rescaled `focus` swings by up to 0.25, so `focus` decides rather than the router. The current classifier never produced such cases in this data.
- **Overall.** Under neutral availability the top doctor is the same under both configurations in 72% of cases; the differences come from the router and the embedding together.

These results do not show that the ranking got worse; the weak proxy slightly favors bge-base. They do show that the ranking's behavior is dominated by a hand-set rescaling rule that amplifies small similarity gaps in small pools. We did not change it. Candidate changes for a later round are to rescale `focus` only when the pool has at least three doctors (or to use the raw cosine gap through a smooth function), and to validate the weights on a clinician-labeled set of concern-to-doctor matches.

## 5. Discussion and limitations

- **What improved and why.** More data lowered log loss by 24%, and the classifier removed the similarity router's characteristic error (specialist chosen on a body-part word). The tuning study shows that the classifier's own settings are near their optimum, so more gain should come from better data and a better embedding, not from further tuning.
- **Single author.** The held-out set is a fair test of *unseen scenarios* but not of *unseen writing style*. The independent slice (the developer's 90 cases) is the better guide to generalization, and there the advantage is small. A clinician or real, de-identified intake text would settle this.
- **Synthetic, unreviewed labels.** All numbers depend on labels written by an AI model and a developer. A clinician may disagree on borderline cases (is a neck lump ENT or General Medicine?). We accepted both for several such cases, which also makes the metrics more lenient for both routers.
- **bge-base was adopted after the fact.** The pre-registered primary candidate was the bge-small classifier; the bge-base classifier was exploratory. Choosing it later rests on the cross-validated log loss (0.291 against 0.365) that was available before the held-out run, on the exploratory held-out results, and on the independently written 90 cases, but it is a post-hoc decision, so the held-out numbers for it are less clean than those for bge-small. The similarity router's thresholds for bge-base were chosen on the training data only, so the comparison with it is fair; the choice of bge-base itself is the post-hoc part.
- **Doctor ranking was not re-tuned.** Doctor ranking uses the same embedding to match a patient's concern to each doctor's focus profile. The existing tests pass with bge-base, and Section 4.11 shows how the ranking changes and where it is fragile, but the weights were set for bge-small and could not be validated without clinician labels.
- **Test exposure.** The development test set has now been examined three times and should be treated as a validation set. The held-out set was used once for the pre-registered decision; the bge-base results on it are exploratory.
- **Rare failures.** The held-out and development sets together contain 418 cases. A wrong-specialist rate of zero is compatible with a true rate of up to about 0.7% (95% bound), so it is not proof of a perfect router.
- **Fairness.** We compared children and adults only: on held-out cases the classifier was right for 100% of children against 91.8% of adults. We did not have data to test other groups.
- **Age features come from an assumption.** The bands and the eligibility rule come from the clinic's configuration, not from data. Gender was not used: the application does not collect it and it is not expected to help routing.

## 6. Conclusion and decision

Training on twice the data produced a clearly better classifier: lower log loss, better calibration, and, on a fresh held-out set, a statistically clear reduction in wrong-specialist routings (0 against 8) and a higher share of acceptable choices (93.1% against 85.3%) without sending more patients to General Medicine. Tuning the classifier's own settings would not help; the embedding model is the one setting with real headroom, and moving to bge-base improved every metric again (97.2% acceptable, 47.2% to General Medicine, no wrong specialists on the held-out set). The hand-tuned similarity router does not benefit from the larger embedding, and no choice of thresholds lets it match the classifier.

**Decision: the classifier is adopted, on the bge-base embedding, for the whole application.** The application defaults are now `EMBEDDING_MODEL=BAAI/bge-base-en-v1.5` and routing policy v5 (`config/routing_policy.v5.yaml`), which uses the classifier `models/routing_classifier.v3` with `p_min = 0.76`. The hand-tuned thresholds are no longer the default router. The similarity router stays in the system as an automatic fallback: if the model file is missing, malformed or incompatible (for example when `EMBEDDING_MODEL` is changed back to bge-small), matching continues with similarity thresholds re-tuned for bge-base (`tau_high = 0.57`, margin 0.12) and records the reason `CLASSIFIER_UNAVAILABLE`. Both the classifier and the fallback therefore use bge-base, and so does the doctor ranking. The previous behavior can be restored by setting `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` and `ROUTING_POLICY_FILE=routing_policy.v2.yaml`; policy v4 (the bge-small classifier) requires the bge-small setting.

Operational notes: the first start downloads the bge-base model (the bge-small model is no longer needed by default), embeddings stored in the database are recomputed automatically for the new model, and embedding one query takes about 7.6 milliseconds instead of 2.7.

**Conditions and next steps.**

1. A clinician must review the labels before either router is used with real patients; this was already true of the hand-tuned router.
2. Collect independently authored, de-identified cases (with consent and privacy review) and repeat the comparison, in particular on cases written by someone other than the author of the training data.
3. Validate the doctor-ranking weights with clinician-labeled concern-to-doctor matches and fix the rescaling of `focus` in small pools (Section 4.11).
4. Keep growing the dataset: the learning curve is still falling, though more slowly.

## Appendix: reproducing the results

```bash
uv run clinic-agent train-router --out models/routing_classifier.v2            # bge-small classifier (policy v4)
uv run clinic-agent train-router --out models/routing_classifier.v3 --embedding-model BAAI/bge-base-en-v1.5   # adopted (policy v5)
uv run clinic-agent eval-routing --router both --split heldout --classifier-policy routing_policy.v4.yaml   # needs EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
uv run clinic-agent eval-routing --router both --split heldout --classifier-policy routing_policy.v5.yaml   # default configuration
uv run python docs/reports/hparam_sensitivity.py                                # sensitivity study
uv run python docs/reports/similarity_embedding_study.py                        # similarity router, both embeddings
uv run --with matplotlib python docs/reports/make_router_figures.py             # figures, curves, bootstrap
uv run pytest tests/test_router_classifier.py
```

| Item | Value |
|---|---|
| Embedding model | Adopted: BAAI/bge-base-en-v1.5, 768 numbers. Pre-registered primary candidate: BAAI/bge-small-en-v1.5, 384 numbers. Both via fastembed |
| Model | Multinomial logistic regression, 6 outputs; bge-small: 389 inputs, 2,340 parameters; bge-base: 773 inputs, 4,644 parameters |
| Loss and optimizer | Cross-entropy plus L2 penalty (`C = 8` for both models); L-BFGS, tolerance 0.0001, converged in about 111 iterations (bge-small, train-only fit) |
| Training rows | 1,520 cases x 3 (original + typo copy + chatty copy) = 4,560 |
| Age encoding | 5 bands (edges 2, 12, 18, 65), weight 0.8 (bge-small) or 1.5 (bge-base) |
| Calibration | None (raw softmax) |
| Threshold `p_min`, second-option margin | bge-small 0.81, bge-base 0.76; margin 0.05 |
| Similarity fallback thresholds (bge-base) | `tau_high = 0.57`, margin 0.12 (re-tuned on train+val), other values as in v2 |
| Policy files and artifacts | Adopted: `config/routing_policy.v5.yaml`, `models/routing_classifier.v3.{npz,json}`. Also: v4 with `models/routing_classifier.v2`, v3 with `models/routing_classifier.v1` |
| Data | `eval/routing_train.yaml`, `eval/routing_val.yaml`, `eval/routing_cases.yaml` + `eval/routing_test.yaml` (development test), `eval/routing_heldout.yaml`; see `eval/ROUTER_DATASET.md` |
| Raw outputs | `eval/reports/routing-compare-heldout-*`, `eval/reports/routing-compare-test-*`, `models/routing_classifier.v2.json`, `docs/reports/router_hparam_sensitivity.json`, `docs/reports/router_similarity_study.json`, `docs/reports/router_training_curves.json`, `docs/reports/router_bootstrap.json` |
