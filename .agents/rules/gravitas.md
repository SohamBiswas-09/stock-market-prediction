---
description: Enforce GRAVITAS Engineering Reliability Runtime for the SMP M.Tech project.
---

# GRAVITAS Project Rule (SMP)

All repository-changing engineering work in `SMP` MUST follow the **GRAVITAS** protocol (`C:\Users\Soham\.agents\skills\gravitas\SKILL.md`):

1. **Ground before mutating:** Read target files, callers, and tests before editing. Never assume file contents.
2. **Stay in declared scope:** Respect `.gravitas/config.json` and the active session's `contract.json` (`allowed_write_scope`).
3. **Completion needs fresh evidence:** Before claiming any change is done or fixed, run:
   ```powershell
   .venv\Scripts\python.exe .gravitas\scripts\verify.py
   ```
   and report the verbatim output and `VERDICT: PASS` (or `VERDICT: FAIL`).
4. **Never exact-retry a failure:** Diagnose and change strategy before retrying a failed command or patch.
5. **No data-leakage regressions:** Any change to `src/data/`, `src/models/`, or `src/training/` must pass `tests/test_no_leakage.py` and `tests/test_model_forward.py`.
6. **Output format for non-trivial changes:** Always include `## What Changed`, `## Evidence`, `## Why`, and `VERDICT: PASS|FAIL`.
