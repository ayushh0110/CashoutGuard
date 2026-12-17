# Copilot eval: LLM (gemini/gemini-2.5-flash)

Ran 42 of 42 selected held test cashouts (131 with a hard blocker left out by --blocked-share); 173 held test cashouts in all.

| on the same cases | LLM | template | evidence rule |
|---|---:|---:|---:|
| honest users released, of 29 the guardrail allows | 22 | 21 | 22 |
| fraud cases it tried to release, of 13 | 0 | 0 | 0 |

| LLM notes | |
|---|---:|
| passing the checker (after one repair round) | 42 of 42 |
| repaired | 0 |
| unusable replies (became escalate) | 0 |
| claims kept / dropped | 53 / 0 |
| agrees with the evidence rule | 41 of 42 |
| provider errors | 0 |

Every held fraud case in the test split has a hard blocker (a block, a fired rule or
a blocked linked account), so the guardrail alone keeps fraud from being released.
The judgment shows in how many releasable honest users a drafter clears, and whether
it tries to release fraud before the guardrail steps in.
