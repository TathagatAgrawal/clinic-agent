# End-to-end flows

This page follows the main journeys through the code so you can see how the modules cooperate. Each flow names the module responsible for each step; the module documents explain the steps in detail.

## 1. A new patient books a visit

In plain English: the patient fills in a short form. The system first checks the words for emergencies, then (if the AI is on) asks it for a neutral summary and, only if the text is too vague, a single clarifying question. The patient reviews and confirms the summary. The system works out which department and doctor fit best (a small trained model chooses the department and states how confident it is; when unsure it picks General Medicine), finds real free times that also don't clash with the patient's own calendar, and shows up to three. The patient picks one, reviews the details and cancellation policy, and confirms. The booking is checked one last time and then saved.

```mermaid
sequenceDiagram
    actor P as Patient
    participant I as intake
    participant S as safety
    participant L as llm
    participant M as matching
    participant C as scheduling
    participant B as booking
    participant DB as PostgreSQL

    P->>I: submit the booking form
    I->>S: evaluate the concern text
    alt emergency or review wording
        S-->>I: urgent or review
        I->>DB: intake escalated, handoff request, audit event
        I-->>P: emergency guidance or "our team will contact you"
    else routine
        S-->>I: routine
        I->>L: scrubbed text (optional, may fail)
        L-->>I: summary, symptoms, optional question
        opt text too vague
            I-->>P: one clarification question
            P->>I: answer or skip
            I->>S: evaluate the answer
        end
        I-->>P: editable summary
        P->>I: confirm summary
        I->>S: evaluate the confirmed text
        I->>M: match the confirmed intake
        M->>C: free slots for the best doctors, skipping the patient's own clashes
        C-->>M: slots
        M->>DB: routing decision and up to three offers
        M-->>I: offers
        I-->>P: choose a time
        P->>I: pick an offer, then confirm
        I->>B: book from the offer
        B->>DB: lock doctor, recheck, insert appointment, audit, notification
        B-->>P: confirmed (or fresh options if the slot was just taken)
    end
```

## 2. The same journey as a state machine of the request

The `intake` row is the whole workflow state, so a refresh or a second device resumes exactly where the patient was.

```mermaid
stateDiagram-v2
    [*] --> needs_clarification: vague text
    [*] --> awaiting_confirm: clear text
    [*] --> escalated: emergency or review wording
    needs_clarification --> awaiting_confirm: answered or skipped
    needs_clarification --> escalated: answer contains a red flag
    awaiting_confirm --> offers_ready: summary confirmed, offers found
    awaiting_confirm --> escalated: edited text has a red flag
    offers_ready --> booked: patient confirms an offer
    offers_ready --> escalated: no openings or patient asks for a person
    offers_ready --> offers_ready: different times requested
    needs_clarification --> abandoned: idle for 24 hours
    awaiting_confirm --> abandoned: idle for 24 hours
    offers_ready --> abandoned: idle for 24 hours
    awaiting_confirm --> superseded: a newer request replaces it
    booked --> [*]
    escalated --> [*]
    abandoned --> [*]
    superseded --> [*]
```

## 3. A follow-up visit

In plain English: from a completed visit the patient taps "Book a follow-up". It works like a normal booking, with three differences: the form asks what has changed, no clarification question is asked, and matching puts the previous doctor first (falling back to other doctors in the same department, or to reception if nobody has openings). The new appointment is linked to the old one.

```mermaid
flowchart TD
    A["Patient opens a completed visit"] --> B{"Completed within 90 days?"}
    B -- "no" --> C["Normal booking form with an explanation"]
    B -- "yes" --> D["Follow-up form: what has changed?"]
    D --> E["Safety check, optional AI summary, confirm"]
    E --> F["Matching: department comes from the previous doctor"]
    F --> G{"Previous doctor has openings?"}
    G -- "yes" --> H["Offers with the previous doctor first"]
    G -- "no" --> I{"Others in that department?"}
    I -- "yes" --> J["Offers from other doctors plus a notice"]
    I -- "no" --> K["Handoff request: follow-up has no slots"]
    H --> L["Booking linked to the earlier visit"]
    J --> L
```

## 4. Rescheduling and cancelling

In plain English: patients can change or cancel online until 12 hours before the visit. After that they are asked to contact the clinic, and staff can still do it with a written reason. A reschedule is all-or-nothing: either the new time is secured and the old one released, or nothing changes.

```mermaid
sequenceDiagram
    actor P as Patient
    participant PO as portal
    participant B as booking
    participant DB as PostgreSQL

    P->>PO: open "Reschedule"
    PO->>PO: policy check (more than 12 hours before the visit)
    PO->>DB: save up to 6 offers: same doctor, first free time on each day, skipping the patient's own clashes
    PO-->>P: list of times
    P->>PO: choose one and confirm
    PO->>B: reschedule(appointment, offer)
    B->>DB: lock doctors, recheck the new slot ignoring the old appointment
    B->>DB: savepoint: mark old rescheduled, insert new, link the two
    alt anything fails
        B->>DB: roll back to the savepoint (old appointment untouched)
        B-->>PO: slot unavailable or overlap
        PO-->>P: fresh options with an explanation
    else success
        B->>DB: audit event and notification in the same transaction
        B-->>P: moved
    end
```

## 5. An emergency in the text

In plain English: wording that suggests an emergency never reaches the AI or the matcher. The patient immediately sees the clinic's emergency guidance with the emergency number, and a handoff request appears on the staff dashboard. The same check runs again on the clarification answer and on every edit to the summary, so a patient cannot slip an emergency in later.

```mermaid
flowchart LR
    T["Patient text: form, answer, or edited summary"] --> N["Normalise: case, punctuation, apostrophes, repeated letters"]
    N --> R["Match the clinic-approved red-flag rules"]
    R --> D{"Most severe match"}
    D -- "urgent" --> U["Show emergency guidance, escalate, create handoff"]
    D -- "review" --> V["Tell the patient the team will call, escalate, create handoff"]
    D -- "none" --> OK["Continue the normal flow"]
    U --> A["Audit event with rule ids only, never the text"]
    V --> A
```

## 6. Staff booking for a patient

In plain English: reception searches for the patient, picks a doctor and appointment type, and clicks a free time. The picker already hides times that clash with the patient's own calendar. Booking inside the minimum lead time is allowed for staff but needs a written reason, which is audited.

```mermaid
flowchart TD
    A["Search the patient (audited)"] --> B["Choose doctor and type"]
    B --> C["Pick a free time (clashes hidden)"]
    C --> D{"Inside the minimum lead time?"}
    D -- "yes" --> E["A reason is required and recorded"]
    D -- "no" --> F["Book"]
    E --> F
    F --> G["Appointment, audit event and patient notice in one transaction"]
```

## 7. What every write has in common

```mermaid
flowchart LR
    A["Route"] --> B["Service method"]
    B --> C["Check permission and policy"]
    C --> D["Lock what must not change underneath us"]
    D --> E["Recheck the facts"]
    E --> F["Write the change"]
    F --> G["Write the audit event"]
    F --> H["Write the notification"]
    G --> I["Commit once, at the end of the request"]
    H --> I
```
