# Copilot eval: template

Ran 173 of 173 selected held test cashouts; 173 held test cashouts in all.

| metric | value |
|---|---:|
| honest users released, of 29 the guardrail allows | 21 |
| fraud cases it tried to release, of 135 | 0 |
| notes passing the checker | 173 of 173 |

Every held fraud case in the test split has a hard blocker (a block, a fired rule or
a blocked linked account), so the guardrail alone keeps fraud from being released.
The judgment shows in how many releasable honest users a drafter clears, and whether
it tries to release fraud before the guardrail steps in.
