# safety: deterministic detection of emergency wording

Files: `safety/engine.py`, `config/red_flags.v1.yaml`.

## In plain English

This is the system's safety net. Before anything else happens to the words a patient types, this module reads them and asks one question: does this sound like an emergency, or like something a person at the clinic should look at before we book anything? It is made of plain, clinic-approved rules (for example "chest pain", "can't breathe", "face drooping", "thinking about hurting myself", "my newborn has a fever"), not an AI model, so it behaves identically every time and works even when the AI is down. The AI is never asked to decide whether something is an emergency, and it can never overrule this module.

There are two serious outcomes. **Urgent**: stop everything, show the clinic's emergency guidance (including the emergency number) and tell the staff. **Review**: stop automatic booking, tell the patient a team member will contact them, and tell the staff. Anything else continues normally.

The rules deliberately lean towards caution. A false alarm costs a receptionist a phone call; a missed emergency could cost much more. The rule list in this repository is a conservative starting point written by the developers and **must be reviewed and approved by a clinician before real use**.

## How it works

```mermaid
flowchart TD
    T["Text from the patient"] --> N["Normalise"]
    N --> M["Try every rule's patterns"]
    M --> C{"Rule has an age condition?"}
    C -- "yes" --> A{"Patient age known and within the limit?"}
    A -- "no" --> S["Skip this rule"]
    A -- "yes" --> H["Rule matches if a pattern is found"]
    C -- "no" --> H
    H --> W["Highest severity among matches wins"]
    S --> W
    W --> R["SafetyResult: disposition, all matched rule ids, guidance key"]
```

### Normalisation

`normalize(text)` makes matching robust to how people actually type: Unicode compatibility folding (so full-width letters work), lower-casing, curly apostrophes turned into straight ones (so "can’t" matches "can't"), runs of three or more identical letters shortened ("heeeelp" becomes "heelp"), punctuation replaced by spaces, and whitespace collapsed. A small number of rules are therefore written to tolerate common variants rather than exact phrases.

### Rules

`red_flags.v1.yaml` lists 24 rules. Each has an id, a disposition (`urgent` or `review`), a list of regular-expression patterns, an optional `guidance` key, and an optional `context` such as `age_max_years`.

| Group | Examples of what is covered |
|-------|------------------------------|
| Urgent: heart and breathing | chest pain, pressure or tightness, "elephant on my chest", cannot breathe, gasping, turning blue |
| Urgent: neurological | face drooping, slurred speech, sudden weakness or numbness on one side, sudden trouble speaking, sudden severe headache, sudden vision loss |
| Urgent: bleeding and collapse | heavy or uncontrolled bleeding, blood pouring, fainting, seizure, unresponsive |
| Urgent: allergy, poisoning | swollen tongue or throat, anaphylaxis, swallowed pills or bleach, overdose |
| Urgent: other | head injury with confusion or vomiting, coughing or vomiting blood, pregnancy with bleeding or severe pain, stiff neck with fever |
| Urgent: self-harm | wanting to die, thinking of suicide or hurting oneself (uses the dedicated crisis wording) |
| Urgent: infants | fever in a newborn or a child up to three months, by text ("my 2 month old") or by the account holder's age |
| Review | getting much worse, spreading fast, after surgery or a procedure, unbearable pain, blood in stool or urine, serious burns, any mention of an infant or baby, a recent head injury |

### Outcomes and wording

`evaluate(text, context)` returns a `SafetyResult`: the `disposition`, every matching `rule_ids` (in file order) and a `guidance_key`. The guidance text comes from the same YAML file and has the clinic's emergency number filled in by `guidance_text(key, disposition)`. Three texts exist: `urgent_default`, `self_harm` (which points to a crisis line and promises the clinic team has been told), and `review_default`. `result_for_rules` rebuilds a result from stored rule ids, so the guidance can be shown again when the patient returns to the page.

`combine(*results)` merges several results into the most severe one with all rule ids. The intake uses it to merge the keyword result with the AI's red-flag hint.

## Where it runs

```mermaid
flowchart LR
    A["Form submitted"] --> E["safety.evaluate"]
    B["Clarification answer"] --> E
    C["Edited summary and symptoms"] --> E
    D["AI red-flag hint"] --> F["merged as review, never lowers"]
    E --> G["combine"]
    F --> G
    G --> H{"Routine?"}
    H -- "yes" --> I["Continue"]
    H -- "no" --> J["Escalate: stop matching, create handoff, audit with rule ids"]
```

- On the very first piece of text, **before any AI call**: red-flag text is never sent to the model (a test asserts the model is not called).
- On the clarification answer, and on every field of the edited summary at confirmation, so emergencies typed later still escalate.
- The AI may add a `review` hint (stored as the rule id `llm_hint`); it can only raise the severity, never lower it.

## Design choices and limits

- **No negation handling.** "No chest pain" still escalates, and so does "I fainted, no I just felt dizzy". Interpreting negation risks suppressing a real emergency on a parsing guess, so the engine stays conservative. Tests document this behaviour.
- **Age context** uses the *account holder's* age (never sent to the AI). A parent describing a baby is caught through the wording rules instead.
- **English only.** Other languages are not covered by the rules.
- **Pure code.** No network, no database, no randomness: the same text always gives the same answer.

## Changing the rules

Edit `config/red_flags.v1.yaml`, run the safety tests, and have a clinician review the change. Avoid backslashes in patterns (use character classes like `[0-9]`) to keep the YAML simple. Add a realistic phrase to the corpus in `tests/test_safety_corpus.py` for every rule you add or change.

## Tests

`test_safety_corpus.py` holds about 80 realistic phrases that must be urgent, review or routine, wording variations (case, punctuation, curly apostrophes, full-width text), age-dependent rules, the documented conservative behaviours, and guidance rendering. `test_intake_edge.py` checks the gate on later steps and that keyword escalation beats an "all clear" model.
