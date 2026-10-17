## What does this change?

<!-- A short plain-English summary, and the issue it closes (for example "Closes #12"). -->

## How was it checked?

<!-- Tests added or run, and anything you tried by hand. -->

## Checklist

- [ ] `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` and `uv run pyright` pass
- [ ] New behaviour has tests, including the awkward cases
- [ ] Docs in `docs/` and the design notes are updated if behaviour changed
- [ ] No real patient information or secrets are included
- [ ] Anything that touches safety rules, booking rules, who can see what, or the audit log has been thought through and described above
